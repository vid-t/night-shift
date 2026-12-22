"""Write RESULTS.md, the tables of the v2 study, from results.json. Standard library only.

    python3 runs/v2/tables.py            # rewrite runs/v2/RESULTS.md
    python3 runs/v2/tables.py --check    # stop with an error if it would change

The README copies rows from these tables word for word; tests/test_v2_results.py checks that it does.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "RESULTS.md"
MINUS = "\u2212"
NAME = {
    "main": ("Night Shift, three runs averaged", "the 3,850-row sample"),
    "matched_hgb": ("Gradient boosting", "the same rows"),
    "matched_rocket": ("MiniRocket", "the same rows"),
    "full_hgb": ("Gradient boosting", "all training rows"),
    "full_rocket": ("MiniRocket", "all training rows"),
    "hints": ("Gradient boosting, computed features only", "the same rows"),
}
SHORT = {"main": "Night Shift", "matched_hgb": "Gradient boosting, same rows", "matched_rocket": "MiniRocket, same rows",
         "full_hgb": "Gradient boosting, all rows", "full_rocket": "MiniRocket, all rows", "hints": "Gradient boosting, features only"}
LOOP = {"P1-PC": "Boiler pressure (P1-PC)", "P1-LC": "Boiler level (P1-LC)", "P1-FC": "Boiler flow (P1-FC)",
        "P1-TC": "Boiler temperature (P1-TC)", "P2-SC": "Turbine speed (P2-SC)", "P3-LC": "Water level (P3-LC)"}
SAME = ["main", "hgb", "xgb", "xgb_slow", "rocket", "xgb_raw"]


def ap(v: float) -> str:
    return f"{v:.3f}"


def signed(v: float) -> str:
    return ("+" if v >= 0 else MINUS) + f"{abs(v):.3f}"


def rng(c: dict, lo: str = "interval") -> str:
    a, b = c[lo]
    return f"{signed(a)} to {signed(b)}"


def p_value(p: float) -> str:
    return f"{p:.3f}" if p >= 0.001 else f"{p:.4f}"


def table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def build() -> str:
    R = json.loads((HERE / "results.json").read_text())
    T, H, X, S, C = R["training"], R["held_out"], R["historical"], R["same_rows"], R["cost"]
    limit = X["false_alarm_limit"]["1pct"]
    L = ["# Night Shift v2: the tables", "",
         "Written by `runs/v2/tables.py` from `results.json`. Do not edit by hand. The README explains every term.", ""]

    L += ["## Training", ""]
    L += table(["What", "Count"], [
        ["Training runs finished", f'{T["finished"]} of {T["runs"]}'],
        ["Training updates", f'{T["updates"]:,}'],
        ["Encoder health checks passed", f'{T["healthy"]:,} of {T["health_checks"]:,}'],
        ["Lowest separation measured", f'{T["lowest_separation"]:.3f} (warning below {T["warning_below"]:.2f})'],
        ["Runs restarted", T["resumes"]],
        ["Files matching the hashes frozen before the historical test", R["checks"]["frozen_before_the_historical_test"]["files"]],
    ])

    L += ["## Held-out recordings", "",
          (f'{H["attacks"]} attacks in seven recordings; {H["rows"]:,} scored loop windows, {H["attacked_rows"]} of them attacked. '
          f'A random ranking scores about {H["chance_ap"]:.2f}.'), ""]
    rows = []
    for key, (name, trained) in NAME.items():
        s = H["systems"][key]
        if key == "main":
            rows.append([name, trained, ap(s["ap"]), "", "", ""])
            continue
        c = H["comparisons"][f"main_vs_{key}"]
        rows.append([name, trained, ap(s["ap"]), f'{signed(c["delta"])} ({rng(c)})', f'{c["wins"]} of {c["recordings"]}',
                     "no clear difference" if c["verdict"] == "no clear difference" else "Night Shift leads"])
    L += table(["Method", "Trained on", "Average precision", "Night Shift minus it (95% range)", "Recordings Night Shift won", "Reading"], rows)
    c = H["comparisons"]["curve-0_vs_main-0"]
    L += table(["Night Shift, one run alone", "Average precision"], [
        *[[f"Run {i + 1}", ap(H["systems"][f"main-{i}"]["ap"])] for i in range(3)],
        ["Run 1 trained without the computed features", ap(H["systems"]["curve-0"]["ap"])],
    ])
    L += [(f'Taking the computed features away from run 1 changes its score by {signed(c["delta"])} ({rng(c)}). '
          f'The three runs differ by {H["seed_range"]:.3f} on an average recording.'), ""]
    L += table(["Recording", "Attacks", *[SHORT[k] for k in ("main", "matched_hgb", "matched_rocket", "full_hgb", "full_rocket", "hints")]],
               [[r["recording"], r["events"], *[ap(H["systems"][k]["per_recording"][i]) for k in NAME]] for i, r in enumerate(H["recordings"])])
    sw = H["swap"]["main"]
    L += ["### Real curves against swapped curves", ""]
    L += table(["Recording", "Real curves", "Curves from other windows, text unchanged"],
               [*[[r["recording"], ap(sw["real"][i]), ap(sw["swapped"][i])] for i, r in enumerate(H["recordings"])],
                ["All seven, weighted by attacks", ap(H["systems"]["main"]["ap"]), ap(sw["swapped_ap"])]])
    L += [f'The drop is {sw["drop"]:.3f} ({sw["interval"][0]:.3f} to {sw["interval"][1]:.3f}), in {sw["recordings_with_a_drop"]} of 7 recordings.', ""]

    L += ["## Historical test, each method at its preset cutoff", "",
          (f'{X["attacks"]} attacks, {X["attacked_loops"]} attacked loop windows, {X["normal_rows"]:,} normal rows, {len(X["recordings"])} recordings. '
          f'The cutoff of each method lets {X["calibration"]["allowed_false_alarms"]} of {X["calibration"]["normal_rows"]} normal validation rows alarm. '
          f'The same rate allows {limit} false alarms here.'), ""]
    L += table(["Method", "Trained on", "Attacks found (of 56)", "Attacked loops found (of 82)", f"False alarms (limit {limit})", "Within the limit", "Average precision"],
               [[name, trained, s["1pct"]["events_found"], s["1pct"]["loops_found"], s["1pct"]["false_alarms"],
                 "yes" if s["1pct"]["status"] == "within" else "no", ap(s["ap"])]
                for key, (name, trained) in NAME.items() for s in [X["systems"][key]]])
    L += table(["Recording", "Attacks", *[SHORT[k] for k in ("main", "matched_hgb", "matched_rocket", "full_hgb")]],
               [[r, X["systems"]["main"]["per_recording"][r]["attacks"],
                 *[f'{X["systems"][k]["per_recording"][r]["attacks_found"]} found, {X["systems"][k]["per_recording"][r]["false_alarms"]} false alarms'
                   for k in ("main", "matched_hgb", "matched_rocket", "full_hgb")]] for r in X["recordings"]])
    L += ["### Attack by attack", ""]
    L += table(["Night Shift against", "Both found", "Only Night Shift", "Only the other", "Neither", "Sign test p"],
               [[SHORT[k], p["both"], p["night_shift_only"], p["other_only"], p["neither"], p_value(p["sign_test_p"])]
                for k, p in X["attack_by_attack"].items()])
    L += ["### By loop: attacked windows found", ""]
    L += table(["Loop", "Attacked windows", *[SHORT[k] for k in ("main", "matched_hgb", "matched_rocket", "full_hgb")]],
               [[LOOP[loop], v["attacked"], v["main"], v["matched_hgb"], v["matched_rocket"], v["full_hgb"]] for loop, v in X["loops"].items()])
    L += ["### Looser cutoffs", ""]
    L += table(["Method", "Trained on", "2% cutoff: attacks found, false alarms", "5% cutoff: attacks found, false alarms"],
               [[name, trained, f'{s["2pct"]["events_found"]}, {s["2pct"]["false_alarms"]}', f'{s["5pct"]["events_found"]}, {s["5pct"]["false_alarms"]}']
                for key, (name, trained) in NAME.items() for s in [X["systems"][key]]])
    L += ["### With hindsight: attacks found when the cutoff is set on the test labels", ""]
    L += table(["False alarms allowed", *[SHORT[k] for k in NAME]],
               [[k, *[X["tradeoff"][s][k][2] for s in NAME]] for k in (0, 5, 9, limit, 20, 30, 40)])
    m = X["missed_by_night_shift"]
    L += [(f'Of the {m["attacks"]} attacks Night Shift missed, {m["with_a_positive_score"]} had an attacked loop with a score above zero, below the cutoff. '
          f'Alarming on every score above zero finds {m["if_every_positive_score_alarmed"]["attacks_found"]} attacks with '
          f'{m["if_every_positive_score_alarmed"]["false_alarms"]} false alarms.'), ""]

    L += ["## One run at a time", "", "Each run at its own cutoff, set the same way. Counted after the results were read.", ""]
    runs = [[f"Night Shift, run {i + 1}", s["attacks_found"], s["false_alarms"], ap(s["ap"])]
            for i, s in enumerate(X["single_runs"][k] for k in ("main-0", "main-1", "main-2"))]
    for key, name in (("hgb", "Gradient boosting, seed"), ("xgb", "XGBoost, seed"), ("xgb_row_orders", "XGBoost, row order"), ("rocket", "MiniRocket, seed")):
        runs += [[f"{name} {i + 1}", s["attacks_found"], s["false_alarms"], ap(s["ap"])] for i, s in enumerate(S["repeats"][key])]
    L += table(["Run", "Attacks found (of 56)", f"False alarms (limit {limit})", "Average precision"], runs)
    pa, n = X["plain_answers"], X["attacks_found_by_n_runs"]
    L += [(f'The three Night Shift runs give the same plain answer on {pa["same_in_all_three_runs"]:,} of {pa["rows"]:,} rows. '
          f'All three found {n["3"]} attacks, two found {n["2"]}, one found {n["1"]}, none found {n["0"]}.'), ""]

    L += ["## Same rows, other methods", "", f'{S["ran"]}.', ""]
    given = {"main": "curves and computed features as text", "hgb": "39 hand-made numbers", "xgb": "39 hand-made numbers",
             "xgb_slow": "39 hand-made numbers", "rocket": "raw curves", "xgb_raw": "raw curves"}
    label = {"main": "Night Shift, three runs averaged", "hgb": "Gradient boosting (scikit-learn)", "xgb": "XGBoost, default settings",
             "xgb_slow": "XGBoost, 300 trees at rate 0.1", "rocket": "MiniRocket", "xgb_raw": "XGBoost, default settings"}
    rows = []
    for key in SAME:
        s = S["systems"][key]
        lead = "" if key == "main" else f'{signed(s["night_shift_minus_it"])} ({rng(s)})'
        rows.append([label[key], given[key], ap(s["held_out_ap"]), lead, s["attacks_found"], s["false_alarms"], "yes" if s["within_limit"] else "no"])
    L += table(["Method", "Given", "Held-out average precision", "Night Shift minus it (95% range)", "Attacks found (of 56)", f"False alarms (limit {limit})", "Within the limit"], rows)

    L += ["## Cost", ""]
    L += table(["What", "Estimate"], [
        ["The campaign of 31 runs", f'{C["campaign_hours"]:.1f} hours on one rented H200, about {C["campaign_usd"]:.0f} US dollars at {C["hourly_usd"]:.2f} an hour'],
        ["The whole day, with the failed first attempt and the diagnosis", f'about {C["whole_day_usd"]:.0f} US dollars'],
        ["Invoice checked", "yes" if C["invoice_verified"] else "no"],
    ])
    return "\n".join(L)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="stop with an error if RESULTS.md would change")
    args = parser.parse_args(argv)
    text = build()
    if args.check:
        if not OUT.is_file() or OUT.read_text() != text:
            raise SystemExit("RESULTS.md is out of date: run runs/v2/tables.py")
        print("RESULTS.md: unchanged")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
