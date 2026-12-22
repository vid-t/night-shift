"""After the campaign: train the classic methods on exactly the rows Night Shift trained on.

Two questions came up when the results were read. Would another boosting library change the picture?
And how far does a classic method move when it is trained again? This script answers both on a
laptop, with no graphics card. It ran once, on 20 December 2026, after the historical test rows had
been scored. Every setting below was fixed before any score was computed, and nothing is tuned.
It is a third look at the historical recordings: read its numbers as description.

    uv run --group controls --with xgboost==3.4.1 python runs/v2/checks/same_rows.py \
        --source work/retrain/clean --data work/retrain/staged

`--source` and `--data` are the folders that "Prepare locally" in training/cloud/V2.md builds.
The script stops if its training rows are not the rows of the neural runs, row for row.

Systems, all trained on the rows of the matching neural run (3,850 for the final runs):
  hgb       scikit-learn gradient boosting on 39 hand-made numbers per window and the loop name.
            This is the campaign's own "matched_hgb", trained again as a check.
  rocket    MiniRocket (10,000 fixed pattern detectors) and a ridge classifier on the raw curves.
            This is the campaign's own "matched_rocket", trained again as a check.
  xgb       XGBoost with the library's default settings on the same 39 numbers.
  xgb_slow  XGBoost with 300 trees at learning rate 0.1. One other setting, to see if it matters.
  xgb_raw   XGBoost with default settings on the raw curves (5 x 300 points), no hand-made numbers.
hgb, rocket and xgb are trained three times (seeds 0 to 2) and averaged, as the campaign did.
xgb is also trained with its rows in three other orders (final runs only).

It writes runs/v2/checks/same_rows.json. Scoring uses the campaign's code, training/cloud/v2_metrics.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "training" / "cloud"), str(REPO / "training"), str(HERE.parent)]

import v2_controls as vc  # the campaign's control code
import v2_metrics as vm  # the campaign's scoring code
from recount import ARCHIVE, CAMPAIGN, TIER, rounded, sign_test
from xgboost import XGBClassifier

from hai.baselines import features
from hai.config import use_table

OUT = HERE / "same_rows.json"
SPLITS = (*vm.FOLDS, "validation", "test")
SEEDS = (0, 1, 2)
ORDERS = (1, 2, 3)
# One scoring pass per entry: the system takes the place of a campaign control in the score folder.
PASSES = [{"matched_hgb": "hgb", "matched_rocket": "rocket"}, {"matched_hgb": "xgb", "matched_rocket": "xgb_slow"}, {"matched_hgb": "xgb_raw"}]
NAMES = {
    "main": "Night Shift, three runs averaged",
    "hgb": "Gradient boosting (scikit-learn), 39 hand-made numbers",
    "xgb": "XGBoost, default settings, the same 39 numbers",
    "xgb_slow": "XGBoost, 300 trees at rate 0.1, the same 39 numbers",
    "rocket": "MiniRocket, raw curves",
    "xgb_raw": "XGBoost, default settings, raw curves only",
}


def xgb(x, y, held, seed, **settings):
    model = XGBClassifier(random_state=seed, n_jobs=4, **settings)
    return model.fit(x, y).predict_proba(held)[:, 1].astype(np.float64)


def flat(tensors):
    curves, flags = tensors
    return np.c_[curves.reshape(len(curves), -1), flags]


def train_all(source: Path, data: Path) -> tuple[dict, dict]:
    """Scores of every system on every split: {system: {split: (ids, runs x rows)}}."""
    use_table("v2")
    path = source / "examples.parquet"
    if vc.sha(path) != vc.PARQUET:
        raise SystemExit("this is not the pinned v2 table")
    train = pd.read_parquet(path, filters=[("split", "=", "train")])
    scores, rows = {}, {"all": {"training_rows": len(train), "attack_rows": int(train.label.eq("attack").sum())}}
    for split in SPLITS:
        target = vc.ids(data / "truth" / f"{split}.jsonl")
        pool, fit = train, "final"
        if split in vm.FOLDS:
            held = train[train.example_id.isin(target)]
            ((release, file),) = held[["version", "file"]].drop_duplicates().to_numpy()
            pool, fit = train[~((train.version == release) & (train.file == file))], split
        else:
            frame = pd.read_parquet(path, filters=[("split", "=", split)])
            held = frame[frame.example_id.isin(target)]
        same = pool[pool.train_use]
        neural = vc.ids(data / "fit" / fit / "train.jsonl")
        if sorted(neural) != sorted(same.example_id) or sorted(target) != sorted(held.example_id):
            raise SystemExit(f"{split}: the rows are not the rows of the neural run")
        if set(same.example_id) & set(held.example_id):
            raise SystemExit(f"{split}: a training row is also scored")
        y = same.label.eq("attack").to_numpy()
        rows[split] = {"training_rows": len(same), "attack_rows": int(y.sum()), "scored_rows": len(held)}
        scales = {(r.version, tag): c for r in pool.itertuples() for tag, c in zip(r.tags, r.scales)}
        x, x_held = features(same, scales), features(held, scales)
        t, t_held = vc.tensor(same), vc.tensor(held)
        runs = {
            "hgb": np.stack([vc.boost(x, y, x_held, s) for s in SEEDS]),
            "rocket": np.stack([vc.rocket(t, t_held, y, s) for s in SEEDS]),
            "xgb": np.stack([xgb(x, y, x_held, s) for s in SEEDS]),
            "xgb_slow": xgb(x, y, x_held, 0, n_estimators=300, learning_rate=0.1)[None, :],
            "xgb_raw": xgb(flat(t), y, flat(t_held), 0)[None, :],
        }
        if split in ("validation", "test"):
            for k in ORDERS:
                order = np.random.default_rng(k).permutation(len(same))
                runs[f"xgb_order{k}"] = xgb(x[order], y[order], x_held, 0)[None, :]
        ids = held.example_id.to_numpy(dtype=str)
        for name, values in runs.items():
            scores.setdefault(name, {})[split] = (ids, values.astype(np.float64))
        rows[split]["numbers_per_window"] = int(x.shape[1])
        print(f"{split}: trained on {len(same)} rows, scored {len(held)}", flush=True)
    return scores, rows


def write_scores(folder: Path, split: str, slot: str, ids, values) -> None:
    lines = [json.dumps({"example_id": i, "margin": float(v)}, allow_nan=False) for i, v in zip(ids, values, strict=True)]
    (folder / "scores" / split / f"{slot}.jsonl").write_text("\n".join(lines) + "\n")


def line(folds: dict, cal: dict, test: dict, slot: str) -> dict:
    at = test["systems"][slot]["at_validation_threshold"]
    out = {
        "held_out_ap": folds["systems"][slot]["ap_event_weighted"],
        "held_out_per_recording": [folds["systems"][slot]["per_recording"][f]["ap"] for f in vm.FOLDS],
        "validation_ap": cal["systems"][slot]["ap"], "historical_ap": test["systems"][slot]["ap"],
        "attacks_found": at["1pct"]["events_found"], "loops_found": at["1pct"]["loops_found"],
        "false_alarms": at["1pct"]["false_alarms"], "within_limit": at["1pct"]["status"] == "within",
        "loops_found_within_limit": test["systems"][slot]["roc_point"]["loops_found"],
    }
    if slot != "main":
        c, p = folds["comparisons"][f"main_vs_{slot}"], test["paired_events"][slot]["1pct"]
        out |= {"night_shift_minus_it": c["delta"], "interval": c["interval"], "recordings_night_shift_won": c["wins"],
                "clear_difference": c["verdict"] != "no clear difference",
                "both": p["both"], "night_shift_only": p["main_only"], "other_only": p["control_only"],
                "sign_test_p": sign_test(p["main_only"], p["control_only"])}
    return out


def score_all(scores: dict) -> dict:
    """Score each system with the campaign's code, in the place of one of its controls."""
    saved = {s: json.loads((CAMPAIGN / vm.OUTPUT[s]).read_text()) for s in vm.STAGES}
    table = {"main": line(saved["folds"], saved["calibrate"], saved["test"], "main")}
    for slots in PASSES:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with tarfile.open(ARCHIVE) as tar:
                tar.extractall(work, filter="data")
            for slot, system in slots.items():
                for split in SPLITS:
                    ids, values = scores[system][split]
                    write_scores(work, split, slot, ids, values.mean(axis=0))
            for stage in vm.STAGES:
                vm.run(stage, work, work, TIER)
            out = {s: json.loads((work / vm.OUTPUT[s]).read_text()) for s in vm.STAGES}
        if line(out["folds"], out["calibrate"], out["test"], "main") != table["main"]:
            raise SystemExit("Night Shift's own numbers moved: the substitution is broken")
        for slot, system in slots.items():
            table[system] = line(out["folds"], out["calibrate"], out["test"], slot)
            if system in ("hgb", "rocket") and table[system] != line(saved["folds"], saved["calibrate"], saved["test"], slot):
                raise SystemExit(f"{system} trained again does not reproduce the campaign's {slot}")
    return {k: {"name": NAMES[k], **v} for k, v in table.items()}


def repeats(scores: dict) -> dict:
    """Each single training of a classic method, at its own cutoff, on the historical test."""
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(ARCHIVE) as tar:
            tar.extractall(tmp, filter="data")
        v, t = vm.load_truth(Path(tmp), "validation", {}), vm.load_truth(Path(tmp), "test", {})
        campaign = {c: {s: vm.load_control(Path(tmp), x, c, {}) for s, x in (("validation", v), ("test", t))}
                    for c in ("matched_hgb", "matched_rocket")}

    def aligned(system, split, truth, run):
        ids, values = scores[system][split]
        by = dict(zip(ids, values[run]))
        return np.array([by[i] for i in truth.ids])

    def one(system, run):
        val, test = aligned(system, "validation", v, run), aligned(system, "test", t, run)
        c = vm.alarm_counts(t, test >= vm.threshold(val[v.primary & ~v.pos], 6))
        return {"attacks_found": c["events_found"], "loops_found": c["loops_found"], "false_alarms": c["false_alarms"], "ap": vm.ap(t.pos, test)}

    out = {system: [one(system, k) for k in range(len(SEEDS))] for system in ("hgb", "xgb", "rocket")}
    base = aligned("xgb", "test", t, 0)
    out["xgb_row_orders"] = []
    for k in ORDERS:
        moved = np.abs(aligned(f"xgb_order{k}", "test", t, 0) - base)
        out["xgb_row_orders"].append({**one(f"xgb_order{k}", 0), "rows_moved_by_more_than_0.1": int((moved > 0.1).sum()),
                                      "median_move": float(np.median(moved)), "largest_move": float(moved.max())})
    largest = {}
    for system, slot in (("hgb", "matched_hgb"), ("rocket", "matched_rocket")):
        largest[system] = max(float(np.abs(np.mean([aligned(system, s, x, k) for k in range(len(SEEDS))], axis=0) - campaign[slot][s]).max())
                              for s, x in (("validation", v), ("test", t)))
    out["largest_difference_to_the_campaign_scores"] = largest
    out["identical_across_seeds"] = {s: bool(all(np.array_equal(scores[s][x][1][0], scores[s][x][1][k]) for x in SPLITS for k in (1, 2)))
                                     for s in ("hgb", "xgb", "rocket")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", type=Path, required=True, help="the rebuilt v2 table (work/retrain/clean)")
    ap.add_argument("--data", type=Path, required=True, help="the staged study data (work/retrain/staged)")
    args = ap.parse_args(argv)
    scores, rows = train_all(args.source.resolve(), args.data.resolve())
    out = {
        "about": "Classic methods trained on the rows of the Night Shift runs, after the campaign. "
                 "Written by runs/v2/checks/same_rows.py; do not edit.",
        "ran": "2026-12-20, after the historical test rows were scored; a third look at those recordings",
        "rows": rows,
        "systems": score_all(scores),
        "repeats": repeats(scores),
        "versions": {p: version(p) for p in ("xgboost", "scikit-learn", "aeon", "numba", "numpy")},
    }
    OUT.write_text(json.dumps(rounded(out), indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
