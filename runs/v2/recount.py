"""Recount the v2 study from its saved files. No graphics card, no data build, no download.

    uv run python runs/v2/recount.py            # check everything, then rewrite runs/v2/results.json
    uv run python runs/v2/recount.py --check    # the same checks; stop if results.json would change

What it does
  1. Unpacks files.tar.gz: the score every system gave every row, the labels of those rows, and the
     record and health log of every training run.
  2. Runs the campaign's own scoring code (training/cloud/v2_metrics.py) on those scores and compares
     the three reports with campaign/folds.json, campaign/thresholds.json and campaign/test.json.
  3. Compares the training records with the hashes the campaign froze in campaign/decision.json
     before it released the historical test rows.
  4. Counts a few things the campaign did not report: each training run on its own, the comparison
     attack by attack, the loops, and how many attacks each system finds as the false-alarm
     allowance grows. These came after the results were read. They describe; they prove nothing new.
  5. Writes results.json: every number the README, the figures and the demo page use.

`--pack CAMPAIGN STAGED` rebuilds files.tar.gz from a campaign results folder and its staged data
(see training/cloud/V2.md). Only the people who ran the campaign need it.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "training" / "cloud"))
import v2_metrics as vm  # the campaign's scoring code, unchanged

ARCHIVE = HERE / "files.tar.gz"
CAMPAIGN = HERE / "campaign"
RESULTS = HERE / "results.json"
SAME_ROWS = HERE / "checks" / "same_rows.json"
TIER = 31
HOURLY_USD = 5.40          # the quoted price of the rented H200, from the campaign's budget record
ALLOWANCE = 40             # the trade-off curves run from 0 to this many false alarms
SYSTEMS = ["main", *vm.CONTROLS]
SEEDS = vm.FINAL_ARMS
STUDY_FITS = [f"final-main-{s}" for s in range(3)] + [
    f"{fold}-{arm}" for fold in vm.FOLDS for arm in ("main-0", "main-1", "main-2", "curve-0")]
# Not published: budget.json names the cloud instance; the logs and the weights stay with the campaign.
ROOT_FILES = ["decision.json", "folds.json", "thresholds.json", "test.json", "freeze.json", "schedule.json", "cost.json"]
FIT_FILES = ["fit.json", "health.jsonl", "monitor_scores.jsonl"]


# ---------------------------------------------------------------- the archive


def pack(campaign: Path, staged: Path) -> None:
    """Write files.tar.gz and campaign/ from a results folder. Same input, same bytes."""
    members = {}
    for path in sorted((campaign / "scores").rglob("*.jsonl")):
        members[path.relative_to(campaign).as_posix()] = path
    for path in sorted((staged / "truth").glob("*.jsonl")):
        members[f"truth/{path.name}"] = path
    for fit in sorted(p for p in (campaign / "fits").iterdir() if p.is_dir()):
        for name in FIT_FILES:
            if (fit / name).is_file():
                members[f"fits/{fit.name}/{name}"] = fit / name
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(members):
            data = members[name].read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tar.addfile(info, io.BytesIO(data))
    with ARCHIVE.open("wb") as out, gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=9) as gz:
        gz.write(raw.getvalue())
    CAMPAIGN.mkdir(exist_ok=True)
    for name in ROOT_FILES:
        (CAMPAIGN / name).write_bytes((campaign / name).read_bytes())
    print(f"packed {len(members)} files into {ARCHIVE.name} ({ARCHIVE.stat().st_size:,} bytes)")


def unpack(into: Path) -> None:
    with tarfile.open(ARCHIVE) as tar:
        tar.extractall(into, filter="data")


# ---------------------------------------------------------------- checks against the campaign


def differences(a, b, path="", skip=("folds_sha256", "thresholds_sha256"), tol=1e-9) -> list[str]:
    """Where two reports differ. Numbers may differ by `tol`: another machine can round the last digit
    of a sum differently. The two hashes of earlier reports then differ too, so they are skipped."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}: keys differ"] if set(a) != set(b) else []
        for k in sorted(set(a) & set(b)):
            if k not in skip:
                out += differences(a[k], b[k], f"{path}/{k}", skip, tol)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: lengths differ"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}/{i}", skip, tol)]
    if isinstance(a, float) and isinstance(b, float):
        return [] if abs(a - b) <= tol else [f"{path}: {a!r} != {b!r}"]
    return [] if a == b and type(a) is type(b) else [f"{path}: {a!r} != {b!r}"]


def rescore(work: Path) -> dict:
    """Run the three scoring stages on the unpacked scores and compare with the saved reports."""
    out = {}
    for stage in vm.STAGES:
        vm.run(stage, work, work, TIER)
        name = vm.OUTPUT[stage]
        fresh, saved = (work / name).read_bytes(), (CAMPAIGN / name).read_bytes()
        diff = [] if fresh == saved else differences(json.loads(fresh), json.loads(saved))
        if diff:
            raise SystemExit(f"{name} does not match the campaign's report:\n  " + "\n  ".join(diff[:20]))
        out[name] = "byte for byte" if fresh == saved else "to nine decimals"
        print(f"{name}: recounted, equal to the campaign's report {out[name]}")
    return out


def check_frozen(work: Path, decision: dict) -> dict:
    """Before it released the historical test rows, the campaign hashed every training record, the
    held-out report, the cutoffs and the list of code and data it ran on. They must be these files."""
    for name, digest in decision["sha256"].items():
        path = (work if name.startswith("fits/") else CAMPAIGN) / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} is not the file frozen in decision.json")
    fits = [n for n in decision["sha256"] if n.startswith("fits/")]
    missing = [f for f in STUDY_FITS if f"fits/{f}/fit.json" not in fits]
    if missing or not {"folds.json", "thresholds.json", "freeze.json"} <= set(decision["sha256"]):
        raise SystemExit(f"decision.json does not cover {missing or 'the reports'}")
    print(f"decision.json: {len(decision['sha256'])} files match the hashes frozen before the historical test")
    return {"files": len(decision["sha256"]), "training_records": len(fits), "of_them_pilots": len(fits) - len(STUDY_FITS)}


# ---------------------------------------------------------------- what the campaign did not report


def sign_test(a: int, b: int) -> float:
    """Exact two-sided sign test: how often would a fair coin split a + b tosses at least this unevenly?"""
    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def found(t: vm.Truth, alarm: np.ndarray) -> set:
    """The attack windows in which at least one attacked loop raised an alarm."""
    return {int(w) for w in np.unique(t.window[t.pos & alarm])}


def tradeoff(t: vm.Truth, score: np.ndarray) -> list[list[int]]:
    """For each allowance k: the lowest cutoff that lets at most k normal rows alarm, and what it finds.
    The cutoff is read off the test labels, so this describes the ranking. It is not a usable cutoff."""
    rows = []
    for k in range(ALLOWANCE + 1):
        c = vm.alarm_counts(t, score >= vm.threshold(score[~t.pos], k))
        rows.append([k, c["false_alarms"], c["events_found"], c["loops_found"]])
    return rows


def historical_extras(work: Path, cal: dict) -> dict:
    inputs: dict = {}
    v, t = vm.load_truth(work, "validation", inputs), vm.load_truth(work, "test", inputs)
    arms_v = {a: vm.load_arm(work, v, a, inputs) for a in SEEDS}
    arms_t = {a: vm.load_arm(work, t, a, inputs) for a in SEEDS}
    score = {"main": vm.ensemble(list(arms_t.values()))["margin"]}
    score |= {c: vm.load_control(work, t, c, inputs) for c in vm.CONTROLS}
    cut = {s: cal["systems"][s]["thresholds"]["1pct"]["value"] for s in SYSTEMS}
    neg_v = v.primary & ~v.pos

    # each training run on its own, at its own cutoff (the campaign fixed only the cutoff of the average)
    seeds, sets = {}, {}
    for a in SEEDS:
        m = arms_t[a]["margin"]
        own = vm.threshold(arms_v[a]["margin"][neg_v], cal["budgets"]["1pct"]["max_false_alarms"])
        alarm = m >= own
        c = vm.alarm_counts(t, alarm)
        sets[a] = found(t, alarm)
        curve = tradeoff(t, m)
        says = arms_t[a]["greedy"] == "attack"
        seeds[a] = {
            "cutoff": own, "attacks_found": c["events_found"], "loops_found": c["loops_found"],
            "false_alarms": c["false_alarms"], "ap": vm.ap(t.pos, m),
            "attacks_at_9_false_alarms": curve[9][2], "attacks_at_14_false_alarms": curve[14][2],
            "says_attack_on_attacked_loops": int((says & t.pos).sum()),
            "says_attack_on_normal_loops": int((says & ~t.pos).sum()),
        }
    events = found(t, np.ones(len(t), bool))
    share = Counter(sum(w in sets[a] for a in SEEDS) for w in events)
    says = np.array([arms_t[a]["greedy"] == "attack" for a in SEEDS])
    same = says.all(axis=0) | (~says).all(axis=0)
    rank = {}
    for i, a in enumerate(SEEDS):
        for b in SEEDS[i + 1:]:
            x, y = arms_t[a]["margin"], arms_t[b]["margin"]
            rank[f"{a} vs {b}"] = {"all_rows": float(spearmanr(x, y)[0]), "attacked_loops": float(spearmanr(x[t.pos], y[t.pos])[0])}

    # the attacks the average missed: was the model leaning towards "attack" but under the cutoff?
    main = score["main"]
    best = {w: float(main[(t.window == w) & t.pos].max()) for w in events}
    missed = [b for b in best.values() if b < cut["main"]]
    lean = vm.alarm_counts(t, main > 0)

    loops = {}
    for loop in sorted(set(t.loop)):
        rows = t.pos & (t.loop == loop)
        loops[loop] = {"attacked": int(rows.sum()), **{s: int((rows & (score[s] >= cut[s])).sum()) for s in SYSTEMS}}

    return {
        "single_runs": seeds,
        "attacks_found_by_n_runs": {str(n): share[n] for n in (3, 2, 1, 0)},
        "plain_answers": {
            "rows": len(t), "same_in_all_three_runs": int(same.sum()),
            "attacked_loops": int(t.pos.sum()), "same_on_attacked_loops": int(same[t.pos].sum()),
        },
        "rank_correlation": rank,
        "missed_by_night_shift": {
            "attacks": len(missed), "with_a_positive_score": sum(b > 0 for b in missed),
            "if_every_positive_score_alarmed": {"attacks_found": lean["events_found"], "false_alarms": lean["false_alarms"]},
        },
        "loops": loops,
        "tradeoff": {"columns": ["allowance", "false_alarms", "attacks_found", "loops_found"],
                     **{s: tradeoff(t, score[s]) for s in SYSTEMS}},
    }


def training(work: Path) -> dict:
    fits, series = [], {}
    for name in STUDY_FITS:
        fit = json.loads((work / "fits" / name / "fit.json").read_text())
        probes = [json.loads(line) for line in (work / "fits" / name / "health.jsonl").read_text().splitlines()]
        if len(probes) != fit["health"]["probes"]:
            raise SystemExit(f"{name}: health log and record disagree")
        series[name] = [[p["step"], round(p["pair_median"], 4)] for p in probes]
        fits.append({
            "name": name, "view": fit["view"], "seed": fit["seed"],
            "train_rows": fit["data"]["train_rows"], "attack_rows": fit["data"]["train_attack_rows"],
            "updates": fit["steps"], "epochs": fit["epochs"], "seconds": round(fit["seconds"], 1),
            "encoder_rate": fit["optimizer"]["lr_encoder"], "resumes": len(fit["resumes"]),
            "train_loss": [round(h["train_loss"], 4) for h in fit["history"]],
            "monitor_loss": [round(h["monitor_loss"], 4) for h in fit["history"]],
            "health_checks": len(probes), "healthy": sum(p["status"] == "healthy" for p in probes),
            "lowest_separation": min(p["pair_median"] for p in probes),
            "highest_weak_share": max(p["tv10"] for p in probes),
            "final_status": fit["health"]["final_status"],
            "reload_max_abs_diff": fit["final"]["reload_max_abs_diff"],
            "start_digests": fit["start"]["digests"], "train_ids_sha256": fit["data"]["train_ids_sha256"],
        })
    one = json.loads((work / "fits" / STUDY_FITS[0] / "fit.json").read_text())
    final = [f for f in fits if f["name"].startswith("final")]
    return {
        "runs": len(fits), "finished": sum(f["final_status"] == "healthy" for f in fits),
        "updates": sum(f["updates"] for f in fits),
        "health_checks": sum(f["health_checks"] for f in fits), "healthy": sum(f["healthy"] for f in fits),
        "lowest_separation": min(f["lowest_separation"] for f in fits),
        "highest_weak_share": max(f["highest_weak_share"] for f in fits),
        "warning_below": one["health"]["warning"]["pair_median_below"],
        "severe_below": one["health"]["severe"]["pair_median_below"],
        "check_every": one["health"]["every"], "panel_size": one["health"]["panel_size"],
        "resumes": sum(f["resumes"] for f in fits),
        "encoder_rates": sorted({f["encoder_rate"] for f in fits}),
        "final_runs_share_start_weights": len({json.dumps(f["start_digests"], sort_keys=True) for f in final}) == 1,
        "final_runs_share_rows": len({f["train_ids_sha256"] for f in final}) == 1,
        "model": {"language_model": one["provenance"]["llm"]["repo"], "start": one["provenance"]["start"]["repo"],
                  "lora_rank": one["provenance"]["lora"]["lora_r"], "lora_dropout": one["provenance"]["lora"]["lora_dropout"],
                  "optimizer": one["optimizer"], "batch_size": one["batch_size"], "gpu": one["versions"]["gpu"]},
        "fits": [{k: v for k, v in f.items() if k not in ("start_digests", "train_ids_sha256")} for f in fits],
        "separation": series,
    }


# ---------------------------------------------------------------- the summary


def heldout(folds: dict) -> dict:
    rec = [{k: r[k] for k in ("fold", "recording", "events", "weight", "primary_rows", "primary_positive", "quiet_windows")}
           for r in folds["recordings"]]
    rows, pos = sum(r["primary_rows"] for r in rec), sum(r["primary_positive"] for r in rec)
    systems = {}
    for name, s in folds["systems"].items():
        systems[name] = {"ap": s["ap_event_weighted"], "ap_equal_weight": s["ap_equal"],
                         "per_recording": [s["per_recording"][f]["ap"] for f in vm.FOLDS]}
    swap = {}
    for name in ("main", "curve-0"):
        per = folds["systems"][name]["per_recording"]
        swapped = [float(np.mean(per[f]["swap_ap"])) for f in vm.FOLDS]
        s = folds["systems"][name]["swap"]
        swap[name] = {
            "real": systems[name]["per_recording"], "swapped": swapped,
            "swapped_ap": sum(r["weight"] * x for r, x in zip(rec, swapped)),
            "drop": s["mean_drop_event_weighted"], "interval": s["interval"],
            "recordings_with_a_drop": s["recordings_with_positive_mean_drop"],
        }
    return {
        "recordings": rec, "attacks": folds["total_events"], "rows": rows, "attacked_rows": pos,
        "chance_ap": pos / rows, "systems": systems, "seed_range": folds["seed_range"]["event_weighted_mean"],
        "comparisons": {k: {x: c[x] for x in ("a", "b", "delta", "interval", "wins", "recordings", "verdict")}
                        for k, c in folds["comparisons"].items()},
        "swap": swap,
        "rules": {"curves_matter": folds["decisions"]["sensor_value"]["passed"],
                  "better_detector": folds["decisions"]["useful_detector"]["passed"],
                  "detail": folds["decisions"]["useful_detector"]["matched"]},
        "resampling": folds["bootstrap"],
    }


def historical(cal: dict, test: dict, extras: dict) -> dict:
    limit = cal["budgets"]["1pct"]["max_false_alarms"]
    allowed = {k: vm.max_alarms(rate, test["counts"]["negatives"]) for k, rate in vm.BUDGETS.items()}
    keep = ("events_found", "loops_found", "exact_attribution", "false_alarms", "quiet_false_alarms", "neighbor_false_alarms", "status")
    systems = {}
    for name in SYSTEMS:
        s = test["systems"][name]
        at = s["at_validation_threshold"]
        systems[name] = {
            "ap": s["ap"], "validation_ap": cal["systems"][name]["ap"],
            "cutoff": cal["systems"][name]["thresholds"]["1pct"]["value"],
            "validation_attacks_found": cal["systems"][name]["thresholds"]["1pct"]["validation"]["events_found"],
            "validation_false_alarms": cal["systems"][name]["thresholds"]["1pct"]["validation"]["false_alarms"],
            **{k: {x: at[k][x] for x in keep} for k in vm.BUDGETS},
            "per_recording": {r: {"attacks": c["events"], "attacks_found": c["events_found"], "false_alarms": c["false_alarms"]}
                              for r, c in at["1pct"]["per_recording"].items()},
            "loops_found_within_limit": s["roc_point"]["loops_found"],
        }
    paired = {}
    for name in vm.CONTROLS:
        p = test["paired_events"][name]["1pct"]
        paired[name] = {"both": p["both"], "night_shift_only": p["main_only"], "other_only": p["control_only"],
                        "neither": p["neither"], "sign_test_p": sign_test(p["main_only"], p["control_only"])}
    swaps = test["systems"]["main"]["at_validation_threshold"]["1pct"]["swaps"]
    return {
        "rows": test["counts"]["rows"], "attacked_loops": test["counts"]["positives"], "normal_rows": test["counts"]["negatives"],
        "attacks": test["counts"]["events"], "quiet_periods": test["counts"]["quiet_periods"],
        "recordings": test["counts"]["recordings"], "false_alarm_limit": allowed,
        "calibration": {"normal_rows": cal["negatives"]["rows"], "attacked_loops": cal["positives"],
                        "attacks": cal["systems"]["main"]["thresholds"]["1pct"]["validation"]["events"],
                        "allowed_false_alarms": limit},
        "systems": systems, "attack_by_attack": paired,
        "with_swapped_curves": {"attacks_found": [s["events_found"] for s in swaps], "false_alarms": [s["false_alarms"] for s in swaps],
                                "ap": test["systems"]["main"]["swap_ap"]},
        "plain_answer_majority": {k: test["greedy"]["majority"][k] for k in ("events_found", "loops_found", "false_alarms")},
        **extras,
    }


def rounded(x):
    """Six decimals: enough for every printed figure, and stable from one machine to the next."""
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return x


def build() -> str:
    saved = {name: json.loads((CAMPAIGN / name).read_text()) for name in ROOT_FILES}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        unpack(work)
        reports = rescore(work)
        frozen = check_frozen(work, saved["decision.json"])
        extras = historical_extras(work, saved["thresholds.json"])
        train = training(work)
    cost = saved["cost.json"]
    hours = cost["campaign_compute"] / HOURLY_USD
    out = {
        "about": "Night Shift v2 study, campaign hai-v2-02, 19 December 2026. Written by runs/v2/recount.py; do not edit.",
        "checks": {"reports_equal_to_the_campaign": reports, "frozen_before_the_historical_test": frozen,
                   "code_commit": saved["freeze.json"]["commit"], "decision_tier": saved["decision.json"]["tier"]},
        "training": train,
        "held_out": heldout(saved["folds.json"]),
        "historical": historical(saved["thresholds.json"], saved["test.json"], extras),
        "same_rows": json.loads(SAME_ROWS.read_text()) if SAME_ROWS.is_file() else None,
        "cost": {"hourly_usd": HOURLY_USD, "campaign_hours": hours, "campaign_usd": cost["campaign_compute"],
                 "whole_day_usd": cost["estimated_compute_to_now"], "invoice_verified": cost["invoice_verified"]},
    }
    return json.dumps(rounded(out), indent=1, allow_nan=False) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="stop with an error if results.json would change")
    ap.add_argument("--pack", nargs=2, metavar=("CAMPAIGN", "STAGED"), type=Path, help="rebuild files.tar.gz")
    args = ap.parse_args(argv)
    if args.pack:
        pack(*args.pack)
        return 0
    text = build()
    if args.check:
        if not RESULTS.is_file() or RESULTS.read_text() != text:
            raise SystemExit("results.json is out of date: run runs/v2/recount.py")
        print("results.json: unchanged")
        return 0
    RESULTS.write_text(text)
    print(f"wrote {RESULTS.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
