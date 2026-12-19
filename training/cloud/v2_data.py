"""Stage the corrected (v2) HAI data for the Nebius retrain, and verify a staged tree.

    .venv/bin/python training/cloud/v2_data.py --source SRC --out DIR    # prepare, then verify
    .venv/bin/python training/cloud/v2_data.py --verify DIR              # verify only

SRC is a v2 output root as `hai-build --table v2` and `hai-export --table v2` write it:
examples.parquet, timenet/examples_table.csv.gz, timenet/AUDIT.md and opentslm/{train,validation,test}.jsonl.
Preparation refuses the source unless every pin in v2_pins.json holds: the corrected task table and its audit
(zero failures), the three exports byte for byte and their ordered IDs, the parquet rebuilding those exports
exactly, the seven fold ID hashes, the duplicate-hour exclusion, the calibration negatives and the donor maps.
Nothing is resampled. Fit sets keep the original training order; the trainer shuffles.

DIR layout (DIR must not exist; it is built in a private temporary sibling and renamed into place):

    fit/{final,fold0..fold6,pilot}/train.jsonl       training rows, label and curves, no prose
    fit/{final,fold0..fold6,pilot}/validation.jsonl  64 monitor rows drawn from that fit's own train.jsonl
    inputs/{fold0..fold6,validation,test,pilot}.jsonl  stripped model inputs, optional donor_ids
    truth/{fold0..fold6,validation,test,pilot}.jsonl   labels joined by example_id: keep local
    manifest.json                                    {"version": "v2", "files": {relative path: sha256}}

`verify(root)` needs only the standard library, so a worker can check the parts it receives
(`verify(root, parts=["fit/fold3"])`). It rejects a changed, missing or extra file, a symbolic link,
a field outside the allowlist, an unknown donor, a fit/held overlap and any ID list that differs from the pins.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import Iterable

PINS = Path(__file__).with_name("v2_pins.json")
VERSION = "v2"
LABELS = ("attack", "normal")
KINDS = ("attack", "normal")
FIT_KEYS = ("example_id", "version", "loop", "loop_name", "label", "window_kind", "answer", "series")
INPUT_KEYS = ("example_id", "version", "loop", "loop_name", "series")
INPUT_OPTIONAL = ("donor_ids",)
TRUTH_KEYS = ("example_id", "window_id", "version", "file", "loop", "label", "window_kind", "scored", "primary",
              "attack_ids", "offset")
SERIES_KEYS = {"role", "name", "values", "scale"}
SOURCE_FILES = ("timenet/examples_table.csv.gz", "timenet/AUDIT.md",
                "opentslm/train.jsonl", "opentslm/validation.jsonl", "opentslm/test.jsonl")
# metadata columns that must agree between the task table and the parquet the exports are rebuilt from
TABLE_CHECK_COLUMNS = ("example_id", "window_id", "version", "file", "split", "window_kind", "anchor", "scored",
                       "start", "loop", "label", "attack_ids", "train_use")
DONOR_COUNT = 3
DONOR_GAP_S = 600
HEX64 = re.compile(r"[0-9a-f]{64}")


class StagingError(Exception):
    """The source or a staged tree failed a check."""


def need(ok: bool, message: str) -> None:
    if not ok:
        raise StagingError(message)


# --- hashing ---------------------------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def id_digest(ids: Iterable[str]) -> str:
    """SHA-256 of the IDs one per line, final newline included, in the given order."""
    h = hashlib.sha256()
    for i in ids:
        h.update((i + "\n").encode())
    return h.hexdigest()


def line(rec: dict) -> str:
    return json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"


def rank_key(salt: str, example_id: str) -> str:
    return hashlib.sha256(f"{salt},{example_id}".encode()).hexdigest()


def load_pins(path: Path = PINS) -> dict:
    pins = json.loads(Path(path).read_text())
    need(pins.get("version") == VERSION, f"{path}: pins are not for {VERSION}")
    return pins


def layout(pins: dict) -> list[str]:
    """Every file a complete staged tree holds besides manifest.json, in a fixed order."""
    folds = [f["name"] for f in pins["folds"]]
    fits = ["final", *folds, "pilot"]
    files = [f"fit/{n}/{s}.jsonl" for n in fits for s in ("train", "validation")]
    for top in ("inputs", "truth"):
        files += [f"{top}/{n}.jsonl" for n in [*folds, "validation", "test", "pilot"]]
    return files


# --- safe reading of the source ----------------------------------------------------------------------------

def regular_file(root: Path, rel: str) -> Path:
    """root/rel as a regular file reached without symbolic links below root."""
    path = root
    for part in Path(rel).parts:
        path = path / part
        need(not path.is_symlink(), f"{path}: symbolic link refused")
    need(path.is_file(), f"{path}: missing")
    return path


def read_audit(path: Path, table_sha: str, rows: int) -> None:
    text = path.read_text()
    need(f"SHA-256 `{table_sha}`, {rows} rows." in text, f"{path}: does not audit the pinned table")
    checks = 0
    for row in text.splitlines():
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        if not row.startswith("|") or len(cells) < 3 or cells[0] in ("check", "") or set(cells[0]) <= {"-"}:
            continue
        need(cells[2] == "0", f"{path}: audit check {cells[0]!r} has {cells[2]} failures")
        checks += 1
    need(checks > 0, f"{path}: no audit checks found")


# --- preparation ----------------------------------------------------------------------------------------------

class Source:
    """The verified v2 export: every pin checked on construction."""

    def __init__(self, root: Path, pins: dict):
        import numpy as np
        import pandas as pd
        from hai.export import record, test_rows

        self.root, self.pins = root, pins
        self._record = record
        files = pins["source_files"]
        for rel in SOURCE_FILES:
            got = file_sha256(regular_file(root, rel))
            need(got == files[rel]["sha256"], f"{rel}: SHA-256 {got} is not the pinned {files[rel]['sha256']}")
        table_sha = files["timenet/examples_table.csv.gz"]["sha256"]
        read_audit(root / "timenet" / "AUDIT.md", table_sha, pins["rows"])

        e = pd.read_parquet(regular_file(root, "examples.parquet"))
        need(len(e) == pins["rows"] and e.example_id.is_unique, "examples.parquet: wrong rows or repeated IDs")
        need((e.example_id == e.window_id + "/" + e.loop).all(), "examples.parquet: IDs are not window/loop")
        need((e.groupby(["version", "file"]).split.nunique() == 1).all(), "a recording spans two splits")
        need(set(e.label) <= set(LABELS) and set(e.window_kind) <= set(KINDS), "unknown label or window kind")
        table = pd.read_csv(regular_file(root, "timenet/examples_table.csv.gz"), dtype=str, keep_default_na=False)
        need(len(table) == len(e), "task table and parquet differ in rows")
        for col in TABLE_CHECK_COLUMNS:
            ours = e[col].dt.strftime("%Y-%m-%d %H:%M:%S") if col == "start" else e[col].astype(str)
            need((table[col].to_numpy() == ours.to_numpy()).all(), f"task table and parquet differ in {col}")
        self.e = e = e.reset_index(drop=True)
        self.tuples = list(e.itertuples())
        self.primary = (e.scored | e.window_kind.eq("normal")).to_numpy()
        masks = {"train": e.train_use.to_numpy(), "validation": (e.split == "validation").to_numpy(),
                 "test": np.asarray(test_rows(e))}
        need(not (masks["train"] & (e.split != "train").to_numpy()).any(), "train_use outside the train split")

        # the parquet must rebuild every export byte for byte: this pins the curves the fold inputs use
        hashers = {k: hashlib.sha256() for k in (*masks, "all")}
        for i, r in enumerate(self.tuples):
            text = line(record(r)).encode()
            hashers["all"].update(text)
            for k, m in masks.items():
                if m[i]:
                    hashers[k].update(text)
        need(hashers["all"].hexdigest() == pins["all_records_sha256"], "examples.parquet: curves differ from pins")
        self.rows = {}
        for k, m in masks.items():
            pin = files[f"opentslm/{k}.jsonl"]
            need(hashers[k].hexdigest() == pin["sha256"], f"examples.parquet does not rebuild {k}.jsonl")
            idx = np.flatnonzero(m)
            ids = e.example_id.to_numpy()[idx]
            need(id_digest(ids) == pin["ordered_id_list_sha256"] and len(idx) == pin["n"], f"{k}: ordered IDs")
            counts = e.label.to_numpy()[idx]
            need({l: int((counts == l).sum()) for l in LABELS} == pin["labels"], f"{k}: label counts")
            self.rows[k] = idx
        for k in ("validation", "test"):
            ids = set(e.example_id.to_numpy()[self.rows[k]])
            need(not ids & set(e.example_id.to_numpy()[self.rows["train"]]), f"{k} shares IDs with train")

        # calibration negatives: the primary normal validation rows, in export order
        val = self.rows["validation"]
        vp = val[self.primary[val]]
        cal = vp[e.label.to_numpy()[vp] == "normal"]
        c = pins["calibration"]
        need(len(vp) == c["primary_rows"] and len(cal) == c["negatives"], "validation primary counts")
        need(id_digest(e.example_id.to_numpy()[cal]) == c["negative_ids_sha256"], "calibration negatives")
        need(self.primary[self.rows["test"]].all(), "a historical test row is outside the primary subset")

        self.folds = [self._fold(f) for f in pins["folds"]]
        held = np.concatenate([f["held"][self.primary[f["held"]]] for f in self.folds])
        need(len(held) == pins["fold_primary_rows"], "fold primary rows")
        self.donors = {}
        csv = ["part,window_id," + ",".join(f"donor_{k}" for k in range(DONOR_COUNT))]
        for part, idx in (("folds", held), ("validation", vp), ("historical", self.rows["test"])):
            csv += self._pairs(part, idx)
        text = "\n".join(csv) + "\n"
        got = hashlib.sha256(text.encode()).hexdigest()
        need(got == pins["donor_map_sha256"], f"donor maps {got} differ from the pinned fixed-sample maps")

    def _fold(self, pin: dict) -> dict:
        import numpy as np
        import pandas as pd

        e = self.e
        version, name = pin["held"].split("/")
        held = ((e.version == version) & (e.file == name)).to_numpy()
        need(held.any() and (e.split[held] == "train").all(), f"{pin['held']}: not a training recording")
        drop = np.zeros(len(e), bool)
        for x in self.pins.get("duplicate_exclusions", []):
            if x["held"] == pin["held"]:
                a, b = pd.Timestamp(x["from"]), pd.Timestamp(x["to"])
                end = e.start + pd.Timedelta(seconds=x["window_s"] - 1)
                d = held & (e.start <= b).to_numpy() & (end >= a).to_numpy()
                need(int(d.sum()) == x["rows"], f"{pin['held']}: duplicate exclusion found {int(d.sum())} rows")
                drop |= d
        held_idx = np.flatnonzero(held & ~drop)
        fit_idx = np.flatnonzero(e.train_use.to_numpy() & ~held)
        ids = e.example_id.to_numpy()
        need(id_digest(ids[fit_idx]) == pin["train_hash"] and len(fit_idx) == pin["n_train"], f"{pin['name']} fit")
        need(id_digest(ids[held_idx]) == pin["eval_hash"] and len(held_idx) == pin["n_eval"], f"{pin['name']} held")
        need(int(self.primary[held_idx].sum()) == pin["matched_n"], f"{pin['name']} primary rows")
        need(set(e.window_id.to_numpy()[fit_idx]).isdisjoint(e.window_id.to_numpy()[held_idx]), "window overlap")
        return {**pin, "fit": fit_idx, "held": held_idx}

    def _pairs(self, part: str, idx) -> list[str]:
        """Three one-to-one donor permutations per recording, blind to labels; fills self.donors."""
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        e = self.e.iloc[idx]
        out = []
        for (v, n), q in e.groupby(["version", "file"], sort=True):
            schema = {}
            for r in q.itertuples():
                sig = (tuple(r.tags), tuple(r.roles), tuple(len(x) for x in r.values))
                need(schema.setdefault(r.loop, sig) == sig, f"{v}/{n} {r.loop}: series layout varies")
            loops = q.groupby("window_id").loop.nunique()
            need((loops == self.pins["loops_per_window"]).all(), f"{v}/{n}: a window lacks a loop")
            windows = q.drop_duplicates("window_id").sort_values("window_id")
            ids = windows.window_id.to_numpy()
            times = windows.start.to_numpy(dtype="datetime64[s]").astype(np.int64)
            ok = np.abs(times[:, None] - times[None, :]) >= DONOR_GAP_S
            donors = np.empty((len(ids), DONOR_COUNT), object)
            for k in range(DONOR_COUNT):
                key = f"night-shift,permutation-{k},{v},{n}"
                seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
                cost = np.random.default_rng(seed).random(ok.shape)
                try:
                    i, j = linear_sum_assignment(np.where(ok, cost, np.inf))
                except ValueError:
                    raise StagingError(f"{v}/{n}: donor map {k} infeasible") from None
                need((i == np.arange(len(ids))).all() and ok[i, j].all(), f"{v}/{n}: donor map {k} infeasible")
                donors[:, k] = ids[j]
                ok[i, j] = False
            for w, d in zip(ids, donors):
                self.donors[w] = list(d)
                out.append(",".join([part, w, *d]))
        return out

    # records -------------------------------------------------------------------------------------------------

    def full(self, i: int) -> dict:
        return self._record(self.tuples[i])

    def fit_record(self, i: int) -> dict:
        r = self.full(i)
        return {"example_id": r["example_id"], "version": r["version"], "loop": r["loop"],
                "loop_name": r["loop_name"], "label": r["label"], "window_kind": r["window_kind"],
                "answer": "", "series": r["series"]}

    def input_record(self, i: int, donors: bool) -> dict:
        r = self.full(i)
        rec = {k: r[k] for k in INPUT_KEYS}
        if donors:
            row = self.tuples[i]
            rec["donor_ids"] = [f"{w}/{row.loop}" for w in self.donors[row.window_id]]
        return rec

    def truth_record(self, i: int) -> dict:
        r = self.tuples[i]
        return {"example_id": r.example_id, "window_id": r.window_id, "version": r.version, "file": r.file,
                "loop": r.loop, "label": r.label, "window_kind": r.window_kind, "scored": bool(r.scored),
                "primary": bool(self.primary[i]), "attack_ids": r.attack_ids, "offset": int(r.offset)}

    def pick(self, idx, n: int, salt: str):
        """n rows of idx in their original order, chosen by a hash rank within each label, both labels kept."""
        import numpy as np

        labels = self.e.label.to_numpy()[idx]
        ids = self.e.example_id.to_numpy()[idx]
        n_attack = int(round(n * (labels == "attack").mean()))
        n_attack = min(max(n_attack, 1), n - 1)
        chosen = set()
        for label, k in (("attack", n_attack), ("normal", n - n_attack)):
            pool = sorted((rank_key(salt, i) for i in ids[labels == label]))
            need(len(pool) >= k, f"{salt}: only {len(pool)} {label} rows for {k}")
            keep = set(pool[:k])
            chosen |= {i for i in ids[labels == label] if rank_key(salt, i) in keep}
        out = np.array([x for x, i in zip(idx, ids) if i in chosen])
        need(len(out) == n, f"{salt}: picked {len(out)} rows, wanted {n}")
        return out


def write_jsonl(path: Path, recs: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        for rec in recs:
            f.write(line(rec))


def stage(src: Source, tmp: Path) -> dict:
    pins, e = src.pins, src.e
    monitor_n, salt = pins["monitor_rows"], pins["salt"]
    fits = {"final": src.rows["train"], **{f["name"]: f["fit"] for f in src.folds}}
    pilot_fold = next(f for f in src.folds if f["name"] == pins["pilot"]["fold"])
    fits["pilot"] = src.pick(pilot_fold["fit"], pins["pilot"]["train_rows"], f"{salt},pilot")
    for name, idx in fits.items():
        write_jsonl(tmp / "fit" / name / "train.jsonl", (src.fit_record(i) for i in idx))
        mon = src.pick(idx, monitor_n, f"{salt},monitor,{name}")
        write_jsonl(tmp / "fit" / name / "validation.jsonl", (src.fit_record(i) for i in mon))
    inputs = {f["name"]: f["held"] for f in src.folds}
    inputs |= {"validation": src.rows["validation"], "test": src.rows["test"], "pilot": pilot_fold["held"]}
    for name, idx in inputs.items():
        write_jsonl(tmp / "inputs" / f"{name}.jsonl", (src.input_record(i, bool(src.primary[i])) for i in idx))
        write_jsonl(tmp / "truth" / f"{name}.jsonl", (src.truth_record(i) for i in idx))
    files = {rel: file_sha256(tmp / rel) for rel in layout(pins)}
    manifest = {"version": VERSION, "files": files}
    fd = os.open(tmp / "manifest.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def prepare(source: Path, out: Path, pins: dict | None = None) -> dict:
    """Check the source against the pins, write DIR atomically, verify it and return its manifest."""
    pins = load_pins() if pins is None else pins
    source, out = Path(source), Path(out)
    need(source.is_dir() and not source.is_symlink(), f"{source}: not a directory")
    src_real, out_real = source.resolve(), out.absolute().parent.resolve() / out.name
    need(not out.exists() and not out.is_symlink(), f"{out}: exists; choose a new directory")
    need(src_real not in out_real.parents and out_real not in src_real.parents and src_real != out_real,
         "source and output must not contain each other")
    staged = Source(src_real, pins)
    out_real.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out_real.name}.", dir=out_real.parent))
    try:
        manifest = stage(staged, tmp)
        verify(tmp, pins=pins)
        os.rename(tmp, out_real)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return manifest


# --- verification (standard library only) ---------------------------------------------------------------

def read_rows(path: Path) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for n, text in enumerate(f, 1):
            need(text.endswith("\n"), f"{path}:{n}: unterminated line")
            try:
                rec = json.loads(text)
            except json.JSONDecodeError as err:
                raise StagingError(f"{path}:{n}: {err}") from None
            need(isinstance(rec, dict), f"{path}:{n}: not an object")
            yield rec


def series_sig(path: Path, rec: dict) -> tuple:
    s = rec.get("series")
    need(isinstance(s, list) and s, f"{path}: {rec.get('example_id')}: no series")
    sig = []
    for x in s:
        need(isinstance(x, dict) and set(x) <= SERIES_KEYS and {"role", "name", "values"} <= set(x),
             f"{path}: {rec['example_id']}: series fields {sorted(x) if isinstance(x, dict) else x}")
        v = x["values"]
        need(isinstance(v, list) and v and all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in v),
             f"{path}: {rec['example_id']}: series values")
        sig.append((x["role"], x["name"], len(v)))
    return tuple(sig)


def window_of(example_id: str, loop: str) -> str:
    need(example_id.endswith("/" + loop), f"{example_id}: ID does not end with its loop")
    return example_id[: -len(loop) - 1]


def recording_of(example_id: str) -> str:
    return "/".join(example_id.split("/")[:2])


def check_common(path: Path, rec: dict, ids: set) -> None:
    for k in ("example_id", "version", "loop", "loop_name"):
        need(isinstance(rec.get(k), str) and rec[k], f"{path}: field {k} missing or empty")
    need(rec["example_id"] not in ids, f"{path}: {rec['example_id']} repeated")
    need(rec["example_id"].startswith(rec["version"] + "/"), f"{path}: {rec['example_id']} version")
    window_of(rec["example_id"], rec["loop"])
    ids.add(rec["example_id"])


def check_fit(path: Path) -> dict:
    ids, order, labels = set(), [], {}
    for rec in read_rows(path):
        need(tuple(rec) == FIT_KEYS, f"{path}: fields {list(rec)} are not {list(FIT_KEYS)}")
        check_common(path, rec, ids)
        need(rec["label"] in LABELS and rec["window_kind"] in KINDS, f"{path}: {rec['example_id']} label")
        need(rec["answer"] == "", f"{path}: {rec['example_id']} carries answer text")
        series_sig(path, rec)
        order.append(rec["example_id"])
        labels[rec["label"]] = labels.get(rec["label"], 0) + 1
    need(all(labels.get(l) for l in LABELS), f"{path}: needs both labels, has {labels}")
    return {"ids": order, "labels": labels}


def check_inputs(path: Path) -> dict:
    ids, order, sig, loop, donors = set(), [], {}, {}, {}
    for rec in read_rows(path):
        keys = tuple(rec)
        need(keys in (INPUT_KEYS, INPUT_KEYS + INPUT_OPTIONAL), f"{path}: fields {list(keys)} not allowed")
        check_common(path, rec, ids)
        i = rec["example_id"]
        order.append(i)
        sig[i], loop[i] = series_sig(path, rec), rec["loop"]
        if "donor_ids" in rec:
            d = rec["donor_ids"]
            need(isinstance(d, list) and len(d) == DONOR_COUNT and all(isinstance(x, str) for x in d)
                 and len(set(d)) == DONOR_COUNT and i not in d, f"{path}: {i}: donor_ids malformed")
            donors[i] = d
    for i, d in donors.items():
        for x in d:
            need(x in sig, f"{path}: {i}: donor {x} is not in this file")
            need(loop[x] == loop[i] and sig[x] == sig[i], f"{path}: {i}: donor {x} has another layout")
            need(recording_of(x) == recording_of(i), f"{path}: {i}: donor {x} from another recording")
            need(x in donors, f"{path}: {i}: donor {x} is outside the primary subset")
    for k in range(DONOR_COUNT):  # each map is a permutation of the primary windows of a recording
        seen = {}
        for i, d in donors.items():
            seen.setdefault(window_of(i, loop[i]), set()).add(window_of(d[k], loop[i]))
        need(all(len(v) == 1 for v in seen.values()), f"{path}: donor map {k} differs between loops of a window")
        targets = [next(iter(v)) for v in seen.values()]
        need(sorted(targets) == sorted(seen), f"{path}: donor map {k} is not one-to-one")
    return {"ids": order, "donors": donors}


def check_truth(path: Path, inputs: dict | None) -> dict:
    ids, order, labels = set(), [], {}
    for rec in read_rows(path):
        need(tuple(rec) == TRUTH_KEYS, f"{path}: fields {list(rec)} are not {list(TRUTH_KEYS)}")
        need(rec["example_id"] not in ids, f"{path}: {rec['example_id']} repeated")
        need(rec["label"] in LABELS and rec["window_kind"] in KINDS, f"{path}: {rec['example_id']} label")
        need(rec["example_id"] == f"{rec['window_id']}/{rec['loop']}", f"{path}: {rec['example_id']} window")
        need(recording_of(rec["example_id"]) == f"{rec['version']}/{rec['file']}", f"{path}: recording")
        ids.add(rec["example_id"])
        order.append(rec["example_id"])
        labels[rec["example_id"]] = (rec["label"], rec["primary"])
    if inputs is not None:
        need(order == inputs["ids"], f"{path}: rows do not match the inputs one for one")
        need({i for i, (_, p) in labels.items() if p} == set(inputs["donors"]), f"{path}: primary rows ≠ donors")
    return {"ids": order, "labels": labels}


def verify(root: Path, parts: Iterable[str] | None = None, pins: dict | None = None) -> dict:
    """Check a staged tree and return its manifest, or raise StagingError.

    `parts` limits the check to files under those prefixes (for example ["fit/final", "inputs/fold2"]);
    every other manifest file must then be absent. Without it the tree must be complete.
    """
    pins = load_pins() if pins is None else pins
    root = Path(root)
    need(root.is_dir() and not root.is_symlink(), f"{root}: not a directory")
    mpath = regular_file(root, "manifest.json")
    try:
        manifest = json.loads(mpath.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        raise StagingError(f"{mpath}: {err}") from None
    need(isinstance(manifest, dict) and set(manifest) == {"version", "files"}, "manifest: keys")
    need(manifest["version"] == VERSION, f"manifest: version {manifest['version']!r} is not {VERSION}")
    files = manifest["files"]
    expected = layout(pins)
    need(isinstance(files, dict) and sorted(files) == sorted(expected), "manifest: files differ from the layout")
    need(all(isinstance(h, str) and HEX64.fullmatch(h) for h in files.values()), "manifest: malformed SHA-256")
    if "staged" in pins:
        need(files == pins["staged"], "manifest: hashes differ from the pinned staged files")

    wanted = None if parts is None else [p.strip("/") for p in parts]
    if wanted is not None:
        need(all(wanted), "parts: empty prefix")

    def selected(rel: str) -> bool:
        return wanted is None or any(rel == p or rel.startswith(p + "/") or rel.startswith(p + ".") for p in wanted)

    present = {rel for rel in expected if selected(rel)}
    need(present, "parts: no staged file matches")
    found = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            need(not stat.S_ISLNK(os.lstat(p).st_mode), f"{p}: symbolic link refused")
        for name in filenames:
            rel = (Path(dirpath) / name).relative_to(root).as_posix()
            if rel != "manifest.json":
                found.add(rel)
    need(found == present, f"files differ from the manifest: extra {sorted(found - present)[:5]}, "
                           f"missing {sorted(present - found)[:5]}")
    for rel in sorted(present):
        got = file_sha256(root / rel)
        need(got == files[rel], f"{rel}: SHA-256 {got} is not the manifest's {files[rel]}")

    folds = {f["name"]: f for f in pins["folds"]}
    source = pins["source_files"]
    fit, inputs, truth = {}, {}, {}
    for rel in sorted(present):
        kind, name = rel.split("/")[0], Path(rel).stem
        if kind == "fit":
            fit[(rel.split("/")[1], name)] = check_fit(root / rel)
        elif kind == "inputs":
            inputs[name] = check_inputs(root / rel)
    for rel in sorted(present):
        if rel.startswith("truth/"):
            truth[Path(rel).stem] = check_truth(root / rel, inputs.get(Path(rel).stem))

    # pinned ID lists, counts and labels
    for (name, part), got in fit.items():
        ids = got["ids"]
        if part == "validation":
            need(len(ids) == pins["monitor_rows"], f"fit/{name}: {len(ids)} monitor rows")
            if (name, "train") in fit:
                need(set(ids) <= set(fit[(name, "train")]["ids"]), f"fit/{name}: monitor rows outside its train")
        elif name == "final":
            pin = source["opentslm/train.jsonl"]
            need(id_digest(ids) == pin["ordered_id_list_sha256"] and got["labels"] == pin["labels"],
                 "fit/final: training IDs differ from the pinned export")
        elif name == "pilot":
            need(len(ids) == pins["pilot"]["train_rows"], "fit/pilot: row count")
            pf = folds[pins["pilot"]["fold"]]["held"]
            need(all(recording_of(i) != pf for i in ids), "fit/pilot: rows from the pilot's held recording")
        else:
            need(id_digest(ids) == folds[name]["train_hash"], f"fit/{name}: IDs differ from the pinned fold")
    for name, got in inputs.items():
        ids = got["ids"]
        if name in folds:
            need(id_digest(ids) == folds[name]["eval_hash"], f"inputs/{name}: IDs differ from the pinned fold")
            need(len(got["donors"]) == folds[name]["matched_n"], f"inputs/{name}: primary rows")
        elif name == "pilot":
            need(id_digest(ids) == folds[pins["pilot"]["fold"]]["eval_hash"], "inputs/pilot: IDs")
        else:
            pin = source[f"opentslm/{name}.jsonl"]
            need(id_digest(ids) == pin["ordered_id_list_sha256"], f"inputs/{name}: IDs differ from the export")
            n = pins["calibration"]["primary_rows"] if name == "validation" else pin["n"]
            need(len(got["donors"]) == n, f"inputs/{name}: {len(got['donors'])} rows carry donors, not {n}")
    for name, got in truth.items():
        if name in ("validation", "test"):
            pin = source[f"opentslm/{name}.jsonl"]
            counts = {l: sum(v[0] == l for v in got["labels"].values()) for l in LABELS}
            need(counts == pin["labels"], f"truth/{name}: label counts")

    # leakage: no held recording, window or ID in the fit that is scored on it
    held_of = {**{n: f["held"] for n, f in folds.items()}, "pilot": folds[pins["pilot"]["fold"]]["held"]}
    for (name, part), got in fit.items():
        ids = set(got["ids"])
        recs = {recording_of(i) for i in ids}
        for target, scored in inputs.items():
            if target in ("validation", "test") or target == name:
                need(ids.isdisjoint(scored["ids"]), f"fit/{name}/{part} shares IDs with inputs/{target}")
                need(recs.isdisjoint({recording_of(i) for i in scored["ids"]}),
                     f"fit/{name}/{part} shares a recording with inputs/{target}")
        if name in held_of:
            need(held_of[name] not in recs, f"fit/{name}/{part} contains its held recording {held_of[name]}")
    return manifest


# --- command line -------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, help="v2 output root to stage from")
    ap.add_argument("--out", type=Path, help="new directory to write")
    ap.add_argument("--verify", type=Path, help="verify a staged directory instead")
    ap.add_argument("--parts", nargs="*", help="with --verify: only these prefixes are present")
    a = ap.parse_args(argv)
    try:
        if a.verify is not None:
            need(a.source is None and a.out is None, "--verify takes no --source or --out")
            manifest = verify(a.verify, parts=a.parts)
            where = a.verify
        else:
            need(a.source is not None and a.out is not None and not a.parts, "need --source and --out")
            manifest = prepare(a.source, a.out)
            where = a.out
    except StagingError as err:
        print(f"v2_data: {err}", file=sys.stderr)
        return 1
    text = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    print(f"verified {len(manifest['files'])} files in {where}; manifest sha256 {hashlib.sha256(text).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
