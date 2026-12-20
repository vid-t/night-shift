"""Build demo/data/v2.json: the retrain (part 6 of the write-up).

    uv run python demo/build_v2.py            # rewrite demo/data/v2.json
    uv run python demo/build_v2.py --check    # stop with an error if it would change

Reads only runs/v2/results.json, which runs/v2/recount.py writes from the saved scores. No answer file,
no curve. The page binds its numbers to this file with data-v="path" and draws part 6's charts from it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "runs" / "v2" / "results.json"
OUT = HERE / "data" / "v2.json"
RECORDING = {"20.07/test1": "HAI 20.07, test1", "21.03/test1": "HAI 21.03, test1", "21.03/test2": "HAI 21.03, test2",
             "21.03/test3": "HAI 21.03, test3", "22.04/test1": "HAI 22.04, test1", "22.04/test2": "HAI 22.04, test2",
             "23.05/hai-test2": "HAI 23.05, test2"}
# key, name on the page, kind (ours | baseline | floor), group heading
SYSTEMS = [
    ("main", "Our model, three runs averaged", "ours", None),
    ("matched_hgb", "Gradient boosting", "baseline", "Trained on the same windows as our model"),
    ("matched_rocket", "MiniRocket", "baseline", None),
    ("full_hgb", "Gradient boosting", "baseline", "Trained on all training windows"),
    ("full_rocket", "MiniRocket", "baseline", None),
    ("hints", "Gradient boosting, computed features only", "floor", "Control: sees the numbers beside the curves, never a curve"),
]


def build() -> dict:
    R = json.loads(SRC.read_text(encoding="utf-8"))
    T, H, X, S = R["training"], R["held_out"], R["historical"], R["same_rows"]
    limit = X["false_alarm_limit"]["1pct"]
    held, test = [], []
    for key, name, kind, group in SYSTEMS:
        row = {"key": key, "name": name, "kind": kind, "group": group, "ap": round(H["systems"][key]["ap"], 3)}
        if key == "main":
            row["single"] = [round(H["systems"][f"main-{i}"]["ap"], 3) for i in range(3)]
        else:
            c = H["comparisons"][f"main_vs_{key}"]
            row |= {"lead": round(c["delta"], 3), "low": round(c["interval"][0], 3), "high": round(c["interval"][1], 3),
                    "won": c["wins"], "clear": c["verdict"] != "no clear difference"}
        held.append(row)
        s = X["systems"][key]
        test.append({"key": key, "name": name, "kind": kind, "group": group, "found": s["1pct"]["events_found"],
                     "loops": s["1pct"]["loops_found"], "false_alarms": s["1pct"]["false_alarms"],
                     "within": s["1pct"]["status"] == "within", "ap": round(s["ap"], 3)})
    swap = H["swap"]["main"]
    recordings = [{"name": RECORDING[r["recording"]], "attacks": r["events"], "real": round(swap["real"][i], 3),
                   "swapped": round(swap["swapped"][i], 3)} for i, r in enumerate(H["recordings"])]
    alone = [X["single_runs"][k] for k in ("main-0", "main-1", "main-2")]
    paired = X["attack_by_attack"]["matched_hgb"]
    out = {
        "training": {
            "runs": T["runs"], "finished": T["finished"], "updates": T["updates"], "checks": T["health_checks"],
            "healthy": T["healthy"], "lowest": round(T["lowest_separation"], 3), "warning": T["warning_below"],
            "sample_rows": T["fits"][0]["train_rows"], "sample_attack_rows": T["fits"][0]["attack_rows"],
            "all_rows": S["rows"]["all"]["training_rows"],
            "separation": [[[step, round(value, 3)] for step, value in points] for points in T["separation"].values()],
        },
        "held_out": {
            "attacks": H["attacks"], "rows": H["rows"], "recordings": len(H["recordings"]), "chance": round(H["chance_ap"], 2),
            "systems": held, "spread": round(H["seed_range"], 3),
            "swap": {"recordings": recordings, "real": round(H["systems"]["main"]["ap"], 3), "swapped": round(swap["swapped_ap"], 3),
                     "drop": round(swap["drop"], 3), "dropped_in": swap["recordings_with_a_drop"]},
            "without_features": round(H["systems"]["curve-0"]["ap"], 3), "with_features": round(H["systems"]["main-0"]["ap"], 3),
        },
        "test": {
            "attacks": X["attacks"], "loops": X["attacked_loops"], "normal": X["normal_rows"], "limit": limit,
            "validation_normal": X["calibration"]["normal_rows"], "validation_allowed": X["calibration"]["allowed_false_alarms"],
            "systems": test,
            "paired": {"both": paired["both"], "ours_only": paired["night_shift_only"], "other_only": paired["other_only"],
                       "p": round(paired["sign_test_p"], 3)},
            "missed": X["missed_by_night_shift"]["attacks"], "missed_leaning": X["missed_by_night_shift"]["with_a_positive_score"],
            "looser": {"found": X["systems"]["main"]["2pct"]["events_found"], "false_alarms": X["systems"]["main"]["2pct"]["false_alarms"]},
            "hindsight": {"ours": X["tradeoff"]["main"][limit][2], "boosting": X["tradeoff"]["matched_hgb"][limit][2]},
        },
        "repeats": [
            {"name": "Our model, one run alone", "note": "three runs of one recipe", "kind": "ours",
             "found": [s["attacks_found"] for s in alone], "false_alarms": [s["false_alarms"] for s in alone]},
            {"name": "Our model, the three averaged", "note": "the design fixed before the test", "kind": "ours",
             "found": [X["systems"]["main"]["1pct"]["events_found"]], "false_alarms": [X["systems"]["main"]["1pct"]["false_alarms"]]},
            {"name": "Gradient boosting", "note": "three seeds", "kind": "baseline",
             "found": [s["attacks_found"] for s in S["repeats"]["hgb"]], "false_alarms": [s["false_alarms"] for s in S["repeats"]["hgb"]]},
            {"name": "MiniRocket", "note": "three seeds", "kind": "baseline",
             "found": [s["attacks_found"] for s in S["repeats"]["rocket"]], "false_alarms": [s["false_alarms"] for s in S["repeats"]["rocket"]]},
        ],
        "agree": {"rows": X["plain_answers"]["rows"], "same": X["plain_answers"]["same_in_all_three_runs"]},
        "raw_curves": {"xgboost": round(S["systems"]["xgb_raw"]["held_out_ap"], 3), "xgboost_numbers": round(S["systems"]["xgb"]["held_out_ap"], 3),
                       "xgboost_found": S["systems"]["xgb"]["attacks_found"]},
        "cost": {"hours": round(R["cost"]["campaign_hours"], 1), "usd": round(R["cost"]["campaign_usd"])},
    }
    # The page's sentences state these outright. Stop if the record ever says otherwise.
    by = {s["key"]: s for s in test}
    assert out["training"]["finished"] == out["training"]["runs"] and out["training"]["healthy"] == out["training"]["checks"]
    assert out["training"]["lowest"] > out["training"]["warning"]
    assert out["held_out"]["swap"]["dropped_in"] == out["held_out"]["recordings"]
    assert [s["key"] for s in held if s.get("clear")] == ["hints"], "only the lead over the features-only control is clear"
    assert by["matched_hgb"]["found"] > by["main"]["found"] and by["matched_hgb"]["false_alarms"] == by["main"]["false_alarms"]
    assert by["main"]["within"] and by["matched_hgb"]["within"] and by["full_hgb"]["within"]
    assert not by["matched_rocket"]["within"] and not by["full_rocket"]["within"]
    assert len(set(out["repeats"][2]["found"])) == 1, "gradient boosting gives one answer"
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="stop with an error if v2.json would change")
    args = parser.parse_args(argv)
    text = json.dumps(build(), separators=(",", ":"), allow_nan=False) + "\n"
    if args.check:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != text:
            raise SystemExit("demo/data/v2.json is out of date: run demo/build_v2.py")
        print("demo/data/v2.json: unchanged")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(HERE.parent)} ({len(text):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
