"""Tests for training/cloud/v2_data.py: staging of the corrected v2 data. No GPU, no network.

Most tests build a small synthetic v2 source with its own pins. The integration test stages the real
verified export when NIGHT_SHIFT_V2_SOURCE points at it (a v2 output root), and is skipped otherwise.
"""
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.training_helpers import LOOPS, TRAINING

spec = importlib.util.spec_from_file_location("training_cloud_v2_data", TRAINING / "cloud" / "v2_data.py")
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)

from hai import export  # noqa: E402

record, write_jsonl = export.record, export.write_jsonl

ROLES = ["target", "measurement", "command"]
# (version, file, split): two training recordings make two folds
RECORDINGS = [("20.07", "test1", "train"), ("21.03", "test1", "train"),
              ("21.03", "val1", "validation"), ("22.04", "test9", "test")]
WINDOWS = 6  # 0 scored attack, 1 unscored attack, 2-5 normal; starts 1,000 s apart
ATTACKED = {"P1-PC", "P1-LC"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(ids) -> str:
    return hashlib.sha256("".join(i + "\n" for i in ids).encode()).hexdigest()


def synthetic_examples() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for r, (version, file, split) in enumerate(RECORDINGS):
        for w in range(WINDOWS):
            start = pd.Timestamp("2020-07-13") + pd.Timedelta(days=r, seconds=1000 * w)
            window_id = f"{version}/{file}/{start:%Y%m%dT%H%M%S}"
            kind = "attack" if w < 2 else "normal"
            for loop in LOOPS:
                label = "attack" if kind == "attack" and loop in ATTACKED else "normal"
                rows.append({
                    "example_id": f"{window_id}/{loop}", "window_id": window_id, "version": version, "file": file,
                    "split": split, "window_kind": kind, "anchor": f"A{r}{w}" if kind == "attack" else "",
                    "offset": 30 + w, "scored": w == 0, "start": start, "loop": loop, "label": label,
                    "attack_ids": f"A{r}{w}" if label == "attack" else "", "loop_uncertain": False,
                    "attack_start_s": 30 if label == "attack" else -1, "attack_end_s": 90 if label == "attack" else -1,
                    "attack_runs": "30-90" if label == "attack" else "",
                    "tags": [f"{loop}_{ro}" for ro in ROLES], "roles": list(ROLES),
                    "values": [rng.normal(size=5).astype("float32") for _ in ROLES],
                    "answer": f"Some prose. Answer: {label}", "no_visible_change": False, "reacting": False,
                    "scales": [1.0, 2.0, 3.0], "train_use": split == "train" and w != 1,
                })
    return pd.DataFrame(rows)


def donor_csv(e: pd.DataFrame, parts) -> str:
    """Independent copy of the fixed-sample donor assignment, for the synthetic pins."""
    from scipy.optimize import linear_sum_assignment
    out = ["part,window_id,donor_0,donor_1,donor_2"]
    for part, q0 in parts:
        for (v, n), q in q0.groupby(["version", "file"], sort=True):
            windows = q.drop_duplicates("window_id").sort_values("window_id")
            ids = windows.window_id.to_numpy()
            t = windows.start.to_numpy(dtype="datetime64[s]").astype(np.int64)
            ok = np.abs(t[:, None] - t[None, :]) >= 600
            cols = []
            for k in range(3):
                seed = int.from_bytes(hashlib.sha256(f"night-shift,permutation-{k},{v},{n}".encode()).digest()[:8], "big")
                cost = np.random.default_rng(seed).random(ok.shape)
                i, j = linear_sum_assignment(np.where(ok, cost, np.inf))
                cols.append(ids[j])
                ok[i, j] = False
            out += [",".join([part, w, *d]) for w, *d in zip(ids, *cols)]
    return "\n".join(out) + "\n"


def make_source(root: Path):
    """A complete synthetic v2 output root and the pins that describe it."""
    e = synthetic_examples()
    (root / "opentslm").mkdir(parents=True)
    (root / "timenet").mkdir()
    e.to_parquet(root / "examples.parquet")
    table = e[list(v2.TABLE_CHECK_COLUMNS)].copy()
    table["start"] = table.start.dt.strftime("%Y-%m-%d %H:%M:%S")
    table.to_csv(root / "timenet" / "examples_table.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    table_sha = sha(root / "timenet" / "examples_table.csv.gz")
    (root / "timenet" / "AUDIT.md").write_text(
        f"# Audit\n\nTable: `examples_table.csv.gz`, SHA-256 `{table_sha}`, {len(e)} rows.\n\n"
        "| check | items checked | failures | note |\n|---|---|---|---|\n| hashes | 4 | 0 | ok |\n| labels | 9 | 0 | ok |\n")
    masks = {"train": e.train_use.to_numpy(), "validation": (e.split == "validation").to_numpy(),
             "test": np.asarray(export.test_rows(e))}
    files = {"timenet/examples_table.csv.gz": {"sha256": table_sha},
             "timenet/AUDIT.md": {"sha256": sha(root / "timenet" / "AUDIT.md")}}
    for name, m in masks.items():
        write_jsonl([record(r) for r in e[m].itertuples()], root / "opentslm" / f"{name}.jsonl")
        files[f"opentslm/{name}.jsonl"] = {
            "sha256": sha(root / "opentslm" / f"{name}.jsonl"),
            "ordered_id_list_sha256": digest(e.example_id[m]), "n": int(m.sum()),
            "labels": {l: int((e.label[m] == l).sum()) for l in ("attack", "normal")}}
    allrecs = hashlib.sha256("".join(v2.line(record(r)) for r in e.itertuples()).encode()).hexdigest()
    primary = e.scored | e.window_kind.eq("normal")
    # recording 21.03/test1 loses its last window to a duplicate-hour exclusion
    last = e[(e.version == "21.03") & (e.file == "test1")].start.max()
    folds, held_parts = [], []
    for i, (version, file, _) in enumerate(RECORDINGS[:2]):
        held = (e.version == version) & (e.file == file)
        if file == "test1" and version == "21.03":
            held &= e.start != last
        fit = e.train_use & ~((e.version == version) & (e.file == file))
        folds.append({"name": f"fold{i}", "held": f"{version}/{file}", "events": 2, "n_train": int(fit.sum()),
                      "n_eval": int(held.sum()), "matched_n": int((held & primary).sum()),
                      "train_hash": digest(e.example_id[fit]), "eval_hash": digest(e.example_id[held])})
        held_parts.append(e[held & primary])
    val = e[masks["validation"] & primary]
    pins = {
        "version": "v2", "rows": len(e), "all_records_sha256": allrecs, "source_files": files,
        "calibration": {"primary_rows": len(val), "negatives": int((val.label == "normal").sum()),
                        "negative_ids_sha256": digest(val.example_id[val.label == "normal"])},
        "folds": folds,
        "duplicate_exclusions": [{"held": "21.03/test1", "from": f"{last:%Y-%m-%d %H:%M:%S}",
                                  "to": f"{last:%Y-%m-%d %H:%M:%S}", "window_s": 300, "rows": len(LOOPS)}],
        "fold_primary_rows": sum(len(p) for p in held_parts), "loops_per_window": len(LOOPS),
        "donor_map_sha256": hashlib.sha256(donor_csv(e, [("folds", pd.concat(held_parts)), ("validation", val),
                                                         ("historical", e[masks["test"]])]).encode()).hexdigest(),
        "salt": "test-salt", "monitor_rows": 4, "pilot": {"fold": "fold1", "train_rows": 6},
    }
    return root, pins


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("v2")
    src, pins = make_source(base / "src")
    out = base / "staged"
    manifest = v2.prepare(src, out, pins=pins)
    return src, pins, out, manifest


@pytest.fixture
def staged_copy(built, tmp_path):
    _, pins, out, _ = built
    dst = tmp_path / "copy"
    shutil.copytree(out, dst)
    return dst, pins


def rows(path):
    return [json.loads(t) for t in path.read_text().splitlines()]


def save(path, recs):
    path.write_text("".join(v2.line(r) for r in recs))


def rehash(root: Path):
    """Rewrite the manifest after a deliberate edit, as a forger would."""
    m = json.loads((root / "manifest.json").read_text())
    m["files"] = {rel: sha(root / rel) for rel in m["files"]}
    (root / "manifest.json").write_text(json.dumps(m))


# --- the staged contract -----------------------------------------------------------------------------------

def test_layout_and_manifest(built):
    _, pins, out, manifest = built
    assert manifest["version"] == "v2" and set(manifest) == {"version", "files"}
    assert sorted(manifest["files"]) == sorted(v2.layout(pins))
    on_disk = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert on_disk == sorted([*manifest["files"], "manifest.json"])
    for rel, h in manifest["files"].items():
        assert sha(out / rel) == h
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert v2.verify(out, pins=pins) == manifest


def test_fit_files_keep_training_order_without_prose(built):
    src, pins, out, _ = built
    train = rows(src / "opentslm" / "train.jsonl")
    final = rows(out / "fit" / "final" / "train.jsonl")
    assert [r["example_id"] for r in final] == [r["example_id"] for r in train]
    for a, b in zip(final, train):
        assert tuple(a) == v2.FIT_KEYS and a["answer"] == ""
        assert {k: a[k] for k in v2.FIT_KEYS if k != "answer"} == {k: b[k] for k in v2.FIT_KEYS if k != "answer"}
    for f in pins["folds"]:
        fit = [r["example_id"] for r in rows(out / "fit" / f["name"] / "train.jsonl")]
        assert digest(fit) == f["train_hash"]
        assert not any(i.startswith(f["held"] + "/") for i in fit)


def test_monitor_and_pilot_rows(built):
    _, pins, out, _ = built
    for name in ["final", *(f["name"] for f in pins["folds"]), "pilot"]:
        train = {r["example_id"] for r in rows(out / "fit" / name / "train.jsonl")}
        mon = rows(out / "fit" / name / "validation.jsonl")
        assert len(mon) == pins["monitor_rows"] and {r["example_id"] for r in mon} <= train
        assert {r["label"] for r in mon} == {"attack", "normal"}
    pilot = rows(out / "fit" / "pilot" / "train.jsonl")
    assert len(pilot) == pins["pilot"]["train_rows"] and {r["label"] for r in pilot} == {"attack", "normal"}
    held = pins["folds"][1]["held"]
    assert not any(r["example_id"].startswith(held + "/") for r in pilot)
    assert [r["example_id"] for r in rows(out / "inputs" / "pilot.jsonl")] == \
        [r["example_id"] for r in rows(out / "inputs" / "fold1.jsonl")]
    assert any("donor_ids" in r for r in rows(out / "inputs" / "pilot.jsonl"))


def test_inputs_are_stripped_and_donors_resolve(built):
    src, pins, out, _ = built
    for name in [*(f["name"] for f in pins["folds"]), "validation", "test", "pilot"]:
        recs = rows(out / "inputs" / f"{name}.jsonl")
        truth = rows(out / "truth" / f"{name}.jsonl")
        assert [r["example_id"] for r in recs] == [t["example_id"] for t in truth]
        by_id = {r["example_id"]: r for r in recs}
        for r, t in zip(recs, truth):
            assert set(r) <= {*v2.INPUT_KEYS, "donor_ids"} and set(v2.INPUT_KEYS) <= set(r)
            assert ("donor_ids" in r) == t["primary"]
            for d in r.get("donor_ids", []):
                assert d in by_id and by_id[d]["loop"] == r["loop"] and d != r["example_id"]
                assert [s["role"] for s in by_id[d]["series"]] == [s["role"] for s in r["series"]]
    test = rows(out / "inputs" / "test.jsonl")
    assert all("donor_ids" in r for r in test)
    assert [r["example_id"] for r in test] == [r["example_id"] for r in rows(src / "opentslm" / "test.jsonl")]
    original = {r["example_id"]: r for r in rows(src / "opentslm" / "validation.jsonl")}
    for r in rows(out / "inputs" / "validation.jsonl"):
        assert r["series"] == original[r["example_id"]]["series"]


def test_folds_hold_every_offset_but_the_excluded_hours(built):
    _, pins, out, _ = built
    truth = rows(out / "truth" / "fold1.jsonl")
    assert len(truth) == pins["folds"][1]["n_eval"]
    assert any(not t["primary"] for t in truth)   # the unscored attack offset is kept
    assert len({t["window_id"] for t in truth}) == WINDOWS - 1   # the duplicate-hour window is gone


def test_prepare_is_deterministic_and_staged_pins_are_enforced(built, tmp_path):
    src, pins, _, manifest = built
    again = v2.prepare(src, tmp_path / "again", pins={**pins, "staged": manifest["files"]})
    assert again == manifest
    wrong = dict(manifest["files"])
    wrong["inputs/test.jsonl"] = "0" * 64
    with pytest.raises(v2.StagingError, match="pinned staged"):
        v2.prepare(src, tmp_path / "third", pins={**pins, "staged": wrong})
    assert not (tmp_path / "third").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".third")]   # no temporary left behind


def test_verify_accepts_a_partial_copy(built, tmp_path):
    _, pins, out, _ = built
    part = tmp_path / "worker"
    (part / "fit").mkdir(parents=True)
    shutil.copytree(out / "fit" / "fold0", part / "fit" / "fold0")
    shutil.copy(out / "manifest.json", part)
    assert v2.verify(part, parts=["fit/fold0"], pins=pins)["version"] == "v2"
    with pytest.raises(v2.StagingError, match="differ from the manifest"):
        v2.verify(part, pins=pins)
    shutil.copy(out / "inputs" / "fold0.jsonl", part / "fold0.jsonl")
    with pytest.raises(v2.StagingError, match="extra"):
        v2.verify(part, parts=["fit/fold0"], pins=pins)


# --- refusing a bad source ------------------------------------------------------------------------------------

def tamper_gzip(src):
    p = src / "timenet" / "examples_table.csv.gz"
    p.write_bytes(gzip.compress(gzip.decompress(p.read_bytes()).replace(b"attack", b"Attack", 1), mtime=0))


def tamper_export(src):
    with open(src / "opentslm" / "validation.jsonl", "a") as f:
        f.write("\n")


def tamper_parquet(src):
    e = pd.read_parquet(src / "examples.parquet")
    e.at[len(e) - 1, "values"] = [np.zeros(5, "float32")] * 3
    e.to_parquet(src / "examples.parquet")


def tamper_symlink(src):
    p = src / "opentslm" / "test.jsonl"
    real = src / "elsewhere.jsonl"
    p.rename(real)
    p.symlink_to(real)


@pytest.mark.parametrize("tamper,message", [
    (tamper_gzip, "examples_table.csv.gz: SHA-256"),
    (tamper_export, "validation.jsonl: SHA-256"),
    (tamper_parquet, "curves differ"),
    (tamper_symlink, "symbolic link"),
    (lambda src: (src / "timenet" / "AUDIT.md").unlink(), "AUDIT.md: missing"),
])
def test_prepare_rejects_a_changed_source(built, tmp_path, tamper, message):
    src, pins, _, _ = built
    bad = tmp_path / "src"
    shutil.copytree(src, bad, symlinks=True)
    tamper(bad)
    with pytest.raises(v2.StagingError, match=message):
        v2.prepare(bad, tmp_path / "out", pins=pins)
    assert not (tmp_path / "out").exists()


def test_prepare_rejects_an_audit_with_failures(built, tmp_path):
    src, pins, _, _ = built
    bad = tmp_path / "src"
    shutil.copytree(src, bad)
    audit = bad / "timenet" / "AUDIT.md"
    audit.write_text(audit.read_text().replace("| labels | 9 | 0 |", "| labels | 9 | 2 |"))
    files = {**pins["source_files"], "timenet/AUDIT.md": {"sha256": sha(audit)}}
    with pytest.raises(v2.StagingError, match="'labels' has 2 failures"):
        v2.prepare(bad, tmp_path / "out", pins={**pins, "source_files": files})


@pytest.mark.parametrize("change,message", [
    (lambda p: p["folds"][0].update(train_hash="0" * 64), "fold0 fit"),
    (lambda p: p["folds"][1].update(eval_hash="0" * 64), "fold1 held"),
    (lambda p: p["duplicate_exclusions"][0].update(rows=1), "duplicate exclusion"),
    (lambda p: p.update(donor_map_sha256="0" * 64), "donor maps"),
    (lambda p: p["calibration"].update(negatives=1), "validation primary counts"),
    (lambda p: p["source_files"]["opentslm/train.jsonl"].update(ordered_id_list_sha256="0" * 64), "ordered IDs"),
])
def test_prepare_rejects_other_pins(built, tmp_path, change, message):
    src, pins, _, _ = built
    other = json.loads(json.dumps(pins))
    change(other)
    with pytest.raises(v2.StagingError, match=message):
        v2.prepare(src, tmp_path / "out", pins=other)


def test_prepare_refuses_existing_or_nested_output(built, tmp_path):
    src, pins, _, _ = built
    (tmp_path / "taken").mkdir()
    with pytest.raises(v2.StagingError, match="exists"):
        v2.prepare(src, tmp_path / "taken", pins=pins)
    with pytest.raises(v2.StagingError, match="contain each other"):
        v2.prepare(src, src / "inside", pins=pins)
    assert not (src / "inside").exists()


# --- refusing a changed staged tree ---------------------------------------------------------------------------

def add_field(root, rel, key, value):
    recs = rows(root / rel)
    recs[0][key] = value
    save(root / rel, recs)


def move_held_row_into_fit(root):
    held = rows(root / "inputs" / "fold0.jsonl")[0]
    fit = rows(root / "fit" / "fold0" / "train.jsonl")
    fit.append({"example_id": held["example_id"], "version": held["version"], "loop": held["loop"],
                "loop_name": held["loop_name"], "label": "attack", "window_kind": "attack", "answer": "",
                "series": held["series"]})
    save(root / "fit" / "fold0" / "train.jsonl", fit)


def foreign_donor(root):
    recs = rows(root / "inputs" / "test.jsonl")
    recs[0]["donor_ids"][0] = "99.99/none/20200101T000000/P1-PC"
    save(root / "inputs" / "test.jsonl", recs)


def swap_series(root):
    recs = rows(root / "inputs" / "validation.jsonl")
    recs[0]["series"][0]["values"][0] += 1.0
    save(root / "inputs" / "validation.jsonl", recs)


@pytest.mark.parametrize("tamper,message", [
    (lambda r: add_field(r, "inputs/fold0.jsonl", "label", "attack"), "not allowed"),
    (lambda r: add_field(r, "inputs/test.jsonl", "scored", True), "not allowed"),
    (lambda r: add_field(r, "fit/final/train.jsonl", "split", "train"), "are not"),
    (lambda r: add_field(r, "fit/fold1/train.jsonl", "answer", "Answer: attack"), "answer text"),
    (move_held_row_into_fit, "IDs differ from the pinned fold"),
    (foreign_donor, "not in this file"),
    (lambda r: add_field(r, "truth/test.jsonl", "label", "normal"), "label counts"),
])
def test_verify_rejects_a_forged_tree(staged_copy, tamper, message):
    root, pins = staged_copy
    tamper(root)
    rehash(root)
    with pytest.raises(v2.StagingError, match=message):
        v2.verify(root, pins=pins)


def test_verify_rejects_changed_bytes_and_unknown_files(staged_copy):
    root, pins = staged_copy
    swap_series(root)
    with pytest.raises(v2.StagingError, match="SHA-256"):
        v2.verify(root, pins=pins)
    rehash(root)
    v2.verify(root, pins=pins)   # a consistent forgery of curves passes structure: the staged pins catch it
    with pytest.raises(v2.StagingError, match="pinned staged"):
        v2.verify(root, pins={**pins, "staged": json.loads((root / "manifest.json").read_text())["files"]
                              | {"inputs/validation.jsonl": "0" * 64}})


@pytest.mark.parametrize("tamper,message", [
    (lambda r: (r / "fit" / "notes.txt").write_text("x"), "extra"),
    (lambda r: (r / "truth" / "test.jsonl").unlink(), "missing"),
    (lambda r: os.symlink(r / "fit" / "final", r / "fit" / "alias"), "symbolic link"),
])
def test_verify_rejects_extra_missing_and_linked_files(staged_copy, tamper, message):
    root, pins = staged_copy
    tamper(root)
    with pytest.raises(v2.StagingError, match=message):
        v2.verify(root, pins=pins)


@pytest.mark.parametrize("edit,message", [
    (lambda m: m.update(version="v1"), "version"),
    (lambda m: m["files"].pop("inputs/test.jsonl"), "layout"),
    (lambda m: m.update(extra=1), "keys"),
])
def test_verify_rejects_a_bad_manifest(staged_copy, edit, message):
    root, pins = staged_copy
    m = json.loads((root / "manifest.json").read_text())
    edit(m)
    (root / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(v2.StagingError, match=message):
        v2.verify(root, pins=pins)


def test_cli_reports_failure_without_traceback(built, tmp_path, capsys):
    _, _, out, _ = built
    assert v2.main(["--verify", str(tmp_path)]) == 1
    assert "v2_data:" in capsys.readouterr().err


# --- the committed pins ---------------------------------------------------------------------------------------

def test_committed_pins_match_the_plan():
    pins = v2.load_pins()
    assert [(f["name"], f["held"]) for f in pins["folds"]] == [
        ("fold0", "20.07/test1"), ("fold1", "21.03/test1"), ("fold2", "21.03/test2"), ("fold3", "21.03/test3"),
        ("fold4", "22.04/test1"), ("fold5", "22.04/test2"), ("fold6", "23.05/hai-test2")]
    assert sum(f["n_train"] for f in pins["folds"]) == 23976
    assert sum(f["matched_n"] for f in pins["folds"]) == pins["fold_primary_rows"] == 6384
    assert sum(f["n_eval"] for f in pins["folds"]) == 9684 and sum(f["events"] for f in pins["folds"]) == 110
    files = pins["source_files"]
    assert files["timenet/examples_table.csv.gz"]["sha256"] == \
        "ccb9b244e12d8055e8d3d2c2969a095512406e4fa77d828611bb65085c8d2bc5"
    assert files["opentslm/train.jsonl"]["ordered_id_list_sha256"] == \
        "df82bc0c30c31d1aac04dbd8f8df07a5bc2e19921ec331cca8bb81a8c8be3e14"
    assert files["opentslm/train.jsonl"]["n"] == 3850 and files["opentslm/test.jsonl"]["n"] == 1536
    assert files["opentslm/test.jsonl"]["labels"] == {"attack": 82, "normal": 1454}
    assert pins["calibration"]["primary_rows"] == 642 and pins["calibration"]["negatives"] == 618
    assert pins["monitor_rows"] == 64 and pins["pilot"]["train_rows"] == 256
    assert sorted(pins["staged"]) == sorted(v2.layout(pins))
    text = (TRAINING / "cloud" / "v2_pins.json").read_text()
    assert "/Users/" not in text and "/private/" not in text and "/tmp/" not in text


@pytest.mark.skipif(not os.environ.get("NIGHT_SHIFT_V2_SOURCE"), reason="set NIGHT_SHIFT_V2_SOURCE to a v2 root")
def test_real_export_stages_to_the_pinned_files(tmp_path):
    source = Path(os.environ["NIGHT_SHIFT_V2_SOURCE"])
    if not source.is_dir():
        pytest.skip(f"{source} missing")
    pins = v2.load_pins()
    manifest = v2.prepare(source, tmp_path / "v2")
    assert manifest["files"] == pins["staged"]
    out = tmp_path / "v2"
    assert len(rows(out / "fit" / "final" / "train.jsonl")) == 3850
    for f in pins["folds"]:
        truth = rows(out / "truth" / f"{f['name']}.jsonl")
        assert len(truth) == f["n_eval"] and sum(t["primary"] for t in truth) == f["matched_n"]
    test = rows(out / "inputs" / "test.jsonl")
    assert len(test) == 1536 and all(len(r["donor_ids"]) == 3 for r in test)
    assert sum("donor_ids" in r for r in rows(out / "inputs" / "validation.jsonl")) == 642
