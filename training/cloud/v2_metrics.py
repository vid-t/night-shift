"""Score the fixed-sample v2 retrain locally: fold study, validation thresholds, one historical check.

    .venv/bin/python training/cloud/v2_metrics.py folds     --data DIR --results PATH --tier 31
    .venv/bin/python training/cloud/v2_metrics.py calibrate --data DIR --results PATH --tier 31
    .venv/bin/python training/cloud/v2_metrics.py test      --data DIR --results PATH --tier 31

Implements sections 5-7 of the Night Shift Nebius plan. Nothing here trains, launches or downloads.

Inputs
  DIR/truth/SPLIT.jsonl            one row per ID: example_id, window_id, version, file, loop,
                                   label (attack|normal), window_kind (attack|normal), scored (bool)
  PATH/scores/SPLIT/ARM.jsonl      one row per truth ID: example_id, margin (float), greedy (str),
                                   swaps ([3 floats] on primary rows, [] elsewhere)
  PATH/scores/SPLIT/CONTROL.jsonl  one row per truth ID: example_id, margin (already averaged over
                                   the seeds that match the tier)
SPLIT is fold0..fold6, validation or test. The primary subset is every row of a scored attack window
plus every quiet row (window_kind normal). Every test row must be primary. Arms per tier on the folds:
17 = main-0, main-1; 24 adds curve-0; 31 adds main-2. Validation and test always use main-0..2.

Stages run in order and write PATH/folds.json, PATH/thresholds.json, PATH/test.json. Each stage
reads only its own split plus the earlier outputs, refuses to start without them and refuses to
overwrite its own output or a later one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

FOLDS = [f"fold{i}" for i in range(7)]
TIER_ARMS = {
    17: ["main-0", "main-1"],
    24: ["main-0", "main-1", "curve-0"],
    31: ["main-0", "main-1", "curve-0", "main-2"],
}
FINAL_ARMS = ["main-0", "main-1", "main-2"]
CURVE_ARM = "curve-0"
CONTROLS = ["matched_hgb", "matched_rocket", "full_hgb", "full_rocket", "hints"]
MATCHED = ["matched_hgb", "matched_rocket"]
FULL = ["full_hgb", "full_rocket"]
N_MAPS = 3
DRAWS = 10_000
BOOT_SEED = 20261219
INTERVAL = (0.025, 0.975)
BUDGETS = {"1pct": Fraction(1, 100), "2pct": Fraction(2, 100), "5pct": Fraction(5, 100)}
MAIN_BUDGET = "1pct"
STAGES = ["folds", "calibrate", "test"]
OUTPUT = {"folds": "folds.json", "calibrate": "thresholds.json", "test": "test.json"}
TRUTH_KEYS = {"example_id", "window_id", "version", "file", "loop", "label", "window_kind", "scored"}
ARM_KEYS = {"example_id", "margin", "greedy", "swaps"}
CONTROL_KEYS = {"example_id", "margin"}
ANSWERS = ("attack", "normal")


class InputError(ValueError):
    """An input file breaks the contract. The stage stops and writes nothing."""


# ---------------------------------------------------------------- reading


def _no_constants(token):
    raise InputError(f"non-finite JSON constant {token}")


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise InputError(f"duplicate key {k!r}")
        out[k] = v
    return out


def read_jsonl(path: Path, label: str, inputs: dict) -> list[dict]:
    """Parse one JSON object per line. Record the SHA-256 of exactly the bytes parsed."""
    if not path.is_file():
        raise InputError(f"missing {label}")
    raw = path.read_bytes()
    inputs[label] = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    rows = []
    for n, line in enumerate(lines, 1):
        try:
            row = json.loads(line, object_pairs_hook=_no_duplicates, parse_constant=_no_constants)
        except (json.JSONDecodeError, InputError) as e:
            raise InputError(f"{label} line {n}: {e}") from None
        if not isinstance(row, dict):
            raise InputError(f"{label} line {n}: not an object")
        rows.append(row)
    if not rows:
        raise InputError(f"{label} is empty")
    return rows


def _finite(x, where: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise InputError(f"{where}: {x!r} is not a finite number")
    return float(x)


@dataclass
class Truth:
    split: str
    ids: np.ndarray        # str, file order
    window: np.ndarray     # int window code, order of first appearance
    window_names: list
    recording: np.ndarray  # "version/file"
    loop: np.ndarray
    pos: np.ndarray
    quiet: np.ndarray
    scored: np.ndarray

    @property
    def primary(self):
        return self.scored | self.quiet

    @property
    def neighbor(self):
        return self.scored & ~self.pos

    def __len__(self):
        return len(self.ids)


def load_truth(data: Path, split: str, inputs: dict) -> Truth:
    label = f"data:truth/{split}.jsonl"
    rows = read_jsonl(data / "truth" / f"{split}.jsonl", label, inputs)
    seen, wins, info = set(), {}, {}
    for n, r in enumerate(rows, 1):
        where = f"{label} line {n}"
        if set(r) == TRUTH_KEYS | {"primary", "attack_ids", "offset"}:
            if r["primary"] is not (r["window_kind"] == "normal" or r["scored"]):
                raise InputError(f"{where}: inconsistent primary flag")
        elif set(r) != TRUTH_KEYS:
            raise InputError(f"{where}: keys {sorted(r)} != {sorted(TRUTH_KEYS)}")
        for k in TRUTH_KEYS - {"scored"}:
            if not isinstance(r[k], str) or not r[k]:
                raise InputError(f"{where}: {k} must be a non-empty string")
        if not isinstance(r["scored"], bool):
            raise InputError(f"{where}: scored must be true or false")
        if r["label"] not in ANSWERS or r["window_kind"] not in ANSWERS:
            raise InputError(f"{where}: label and window_kind must be attack or normal")
        if r["example_id"] in seen:
            raise InputError(f"{where}: duplicate example_id {r['example_id']}")
        seen.add(r["example_id"])
        quiet = r["window_kind"] == "normal"
        if quiet and (r["label"] != "normal" or r["scored"]):
            raise InputError(f"{where}: a quiet row must be normal and unscored")
        key = (r["version"] + "/" + r["file"], r["window_kind"], r["scored"])
        w = r["window_id"]
        if w not in info:
            info[w] = key
            wins[w] = set()
        elif info[w] != key:
            raise InputError(f"{where}: window {w} mixes recordings, kinds or scored flags")
        if r["loop"] in wins[w]:
            raise InputError(f"{where}: loop {r['loop']} twice in window {w}")
        wins[w].add(r["loop"])
    names = list(info)
    code = {w: i for i, w in enumerate(names)}
    t = Truth(
        split=split,
        ids=np.array([r["example_id"] for r in rows], dtype=object),
        window=np.array([code[r["window_id"]] for r in rows]),
        window_names=names,
        recording=np.array([r["version"] + "/" + r["file"] for r in rows], dtype=object),
        loop=np.array([r["loop"] for r in rows], dtype=object),
        pos=np.array([r["label"] == "attack" for r in rows]),
        quiet=np.array([r["window_kind"] == "normal" for r in rows]),
        scored=np.array([r["scored"] for r in rows]),
    )
    hits = np.bincount(t.window, weights=t.pos & t.scored, minlength=len(names))
    for w, i in code.items():
        if info[w][2] and hits[i] == 0:
            raise InputError(f"{label}: scored window {w} has no targeted loop")
    if not t.scored.any():
        raise InputError(f"{label}: no scored attack window")
    if split == "test" and not t.primary.all():
        raise InputError(f"{label}: every test row must be a scored attack row or a quiet row")
    return t


def _keyed(rows, truth: Truth, keys: set, label: str) -> list[dict]:
    """Strict join: exactly one row per truth ID, nothing else, in truth order."""
    by = {}
    for n, r in enumerate(rows, 1):
        if set(r) != keys:
            raise InputError(f"{label} line {n}: keys {sorted(r)} != {sorted(keys)}")
        i = r["example_id"]
        if not isinstance(i, str) or i in by:
            raise InputError(f"{label} line {n}: bad or duplicate example_id {i!r}")
        by[i] = r
    want = set(truth.ids)
    if set(by) != want:
        miss, extra = sorted(want - set(by)), sorted(set(by) - want)
        raise InputError(f"{label}: {len(miss)} missing IDs {miss[:3]}, {len(extra)} unknown IDs {extra[:3]}")
    return [by[i] for i in truth.ids]


def load_arm(results: Path, truth: Truth, arm: str, inputs: dict) -> dict:
    label = f"results:scores/{truth.split}/{arm}.jsonl"
    rows = _keyed(read_jsonl(results / "scores" / truth.split / f"{arm}.jsonl", label, inputs), truth, ARM_KEYS, label)
    margin = np.array([_finite(r["margin"], f"{label} {r['example_id']} margin") for r in rows])
    greedy = []
    swaps = np.full((len(truth), N_MAPS), np.nan)
    for j, r in enumerate(rows):
        where = f"{label} {r['example_id']}"
        if not isinstance(r["greedy"], str):
            raise InputError(f"{where}: greedy must be a string")
        greedy.append(r["greedy"])
        s = r["swaps"]
        if not isinstance(s, list):
            raise InputError(f"{where}: swaps must be a list")
        if truth.primary[j]:
            if len(s) != N_MAPS:
                raise InputError(f"{where}: a primary row needs {N_MAPS} swap margins, got {len(s)}")
            swaps[j] = [_finite(x, f"{where} swap") for x in s]
        elif s:
            raise InputError(f"{where}: swaps on a non-primary row; unscored shifts carry none")
    return {"margin": margin, "greedy": np.array(greedy, dtype=object), "swaps": swaps}


def load_control(results: Path, truth: Truth, name: str, inputs: dict) -> np.ndarray:
    label = f"results:scores/{truth.split}/{name}.jsonl"
    rows = _keyed(read_jsonl(results / "scores" / truth.split / f"{name}.jsonl", label, inputs), truth, CONTROL_KEYS, label)
    return np.array([_finite(r["margin"], f"{label} {r['example_id']} margin") for r in rows])


def ensemble(arms: list[dict]) -> dict:
    """Equal average of raw margins (and of each swap map) over the members, in a fixed order."""
    return {
        "margin": np.sum([a["margin"] for a in arms], axis=0) / len(arms),
        "swaps": np.sum([a["swaps"] for a in arms], axis=0) / len(arms),
    }


def greedy_report(arm: dict, truth: Truth) -> dict:
    g, m = arm["greedy"], arm["margin"]
    valid = np.isin(g, ANSWERS)
    says = g == "attack"
    zero = valid & (m == 0)
    agree = valid & ~zero & (says == (m > 0))
    out = {
        "rows": len(g),
        "invalid": int((~valid).sum()),
        "agree_with_margin_sign": int(agree.sum()),
        "disagree_with_margin_sign": int((valid & ~zero & ~agree).sum()),
        "zero_margin": int(zero.sum()),
    }
    p = truth.primary
    out["primary"] = {"rows": int(p.sum()), "invalid": int((~valid & p).sum()), "agree_with_margin_sign": int((agree & p).sum())}
    return out


def swap_unchanged(arm: dict, truth: Truth) -> list[int]:
    p = truth.primary
    return [int((arm["swaps"][p, k] == arm["margin"][p]).sum()) for k in range(N_MAPS)]


# ---------------------------------------------------------------- AP and resampling


def ap(y, s) -> float:
    return float(average_precision_score(y, s))


def ap_draws(y: np.ndarray, s: np.ndarray, mult: np.ndarray, unit: np.ndarray, chunk: int = 200) -> np.ndarray:
    """AP for every row of `mult` (draws x units), each row of the data weighted by its unit's count.
    Ties enter as one group, as in scikit-learn."""
    order = np.argsort(-s, kind="stable")
    ys, ss, us = y[order].astype(float), s[order], unit[order]
    ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
    out = np.empty(len(mult))
    for a in range(0, len(mult), chunk):
        w = mult[a:a + chunk][:, us].astype(float)
        n = w.cumsum(axis=1)[:, ends]
        p = (w * ys).cumsum(axis=1)[:, ends]
        if (p[:, -1] <= 0).any():
            raise ValueError("a resample has no positive row")
        dp = np.diff(p, axis=1, prepend=0)
        prec = np.divide(p, n, out=np.zeros_like(p), where=n > 0)
        out[a:a + chunk] = (prec * dp).sum(axis=1) / p[:, -1]
    for i in sorted({0, 1, len(mult) - 1}):
        ref = average_precision_score(y, s, sample_weight=mult[i, unit])
        assert np.isclose(out[i], ref, rtol=0, atol=1e-12), (out[i], ref)
    return out


def draws_for(truth: Truth, rows: np.ndarray, rng, draws: int):
    """Resample whole scored attack windows and whole quiet windows separately. Row 0 is the data."""
    w = truth.window[rows]
    first = sorted(np.unique(w, return_index=True)[1])
    order = w[first]
    ev = np.array([c for c in order if truth.scored[rows][w == c][0]])
    qu = np.array([c for c in order if truth.quiet[rows][w == c][0]])
    if len(ev) + len(qu) != len(order):
        raise InputError("primary subset holds a window that is neither scored nor quiet")
    parts = [rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=draws) for g in (ev, qu) if len(g)]
    mult = np.vstack([np.ones(len(order), dtype=np.int64), np.hstack(parts)])
    lookup = {c: i for i, c in enumerate(np.r_[ev, qu])}
    return mult, np.array([lookup[c] for c in w]), len(ev)


def interval(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.quantile(x[1:], INTERVAL)]


def verdict(lo: float, hi: float, a: str, b: str) -> str:
    if lo > 0:
        return f"{a} leads"
    if hi < 0:
        return f"{b} leads"
    return "no clear difference"


# ---------------------------------------------------------------- stage 1: folds


def stage_folds(data: Path, results: Path, tier: int, draws: int | None = None) -> dict:
    draws = DRAWS if draws is None else draws
    inputs: dict = {}
    arms = TIER_ARMS[tier]
    seeds = [a for a in arms if a.startswith("main-")]
    curve = CURVE_ARM in arms
    folds, recordings, ignored = [], {}, []
    seen_ids, seen_windows = set(), set()
    for f in FOLDS:
        t = load_truth(data, f, inputs)
        recs = set(t.recording)
        if len(recs) != 1:
            raise InputError(f"{f}: one held recording expected, found {sorted(recs)}")
        rec = recs.pop()
        if rec in recordings.values():
            raise InputError(f"{f}: recording {rec} is held twice")
        if seen_ids & set(t.ids) or seen_windows & set(t.window_names):
            raise InputError(f"{f}: shares IDs or windows with an earlier fold")
        seen_ids |= set(t.ids)
        seen_windows |= set(t.window_names)
        recordings[f] = rec
        arm = {a: load_arm(results, t, a, inputs) for a in arms}
        ctl = {c: load_control(results, t, c, inputs) for c in CONTROLS}
        present = sorted(p.stem for p in (results / "scores" / f).glob("*.jsonl"))
        ignored += [f"{f}/{p}" for p in present if p not in arms and p not in CONTROLS]
        folds.append((f, t, arm, ctl))

    events = {f: len(np.unique(t.window[t.scored])) for f, t, _, _ in folds}
    total = sum(events.values())
    weight = {f: events[f] / total for f in events}
    rng = np.random.default_rng(BOOT_SEED)

    # name -> fold -> (margin, swaps or None)
    def systems(t, arm, ctl):
        s = {"main": ensemble([arm[a] for a in seeds])}
        for a in arms:
            s[a] = arm[a]
        for c in CONTROLS:
            s[c] = {"margin": ctl[c], "swaps": None}
        return s

    per = {}       # system -> fold -> dict
    boot = {}      # key -> fold -> draws array
    boot_keys = ["main", "main-0", *CONTROLS] + ([CURVE_ARM] if curve else [])
    swap_boot = ["main"] + ([CURVE_ARM] if curve else [])
    rec_rows, greedy, unchanged = [], {}, {}
    for f, t, arm, ctl in folds:
        p = np.flatnonzero(t.primary)
        mult, unit, n_ev = draws_for(t, p, rng, draws)
        y = t.pos[p]
        rec_rows.append({
            "fold": f, "recording": recordings[f], "events": events[f], "weight": weight[f],
            "primary_rows": int(len(p)), "primary_positive": int(y.sum()),
            "quiet_windows": int(len(np.unique(t.window[t.quiet]))), "all_rows": len(t),
            "all_positive": int(t.pos.sum()),
        })
        greedy[f] = {a: greedy_report(arm[a], t) for a in arms}
        unchanged[f] = {a: swap_unchanged(arm[a], t) for a in arms}
        for name, sysm in systems(t, arm, ctl).items():
            m = sysm["margin"]
            row = {"ap": ap(y, m[p]), "ap_all_offsets": ap(t.pos, m)}
            if sysm["swaps"] is not None:
                row["swap_ap"] = [ap(y, sysm["swaps"][p, k]) for k in range(N_MAPS)]
                row["swap_drop"] = [row["ap"] - v for v in row["swap_ap"]]
                row["mean_swap_drop"] = float(np.mean(row["swap_drop"]))
            per.setdefault(name, {})[f] = row
            if name in boot_keys:
                boot.setdefault(name, {})[f] = ap_draws(y, m[p], mult, unit)
            if name in swap_boot:
                maps = [ap_draws(y, sysm["swaps"][p, k], mult, unit) for k in range(N_MAPS)]
                boot.setdefault(name + "#swap", {})[f] = np.mean(maps, axis=0)

    def weighted(vals: dict, skip=None) -> float:
        keep = [f for f in vals if f != skip]
        return float(sum(weight[f] * vals[f] for f in keep) / sum(weight[f] for f in keep))

    summary = {}
    for name, rows in per.items():
        apf = {f: r["ap"] for f, r in rows.items()}
        allf = {f: r["ap_all_offsets"] for f, r in rows.items()}
        summary[name] = {
            "per_recording": rows,
            "ap_event_weighted": weighted(apf),
            "ap_equal": float(np.mean(list(apf.values()))),
            "all_offsets_event_weighted": weighted(allf),
            "all_offsets_equal": float(np.mean(list(allf.values()))),
            "leave_one_out_event_weighted": {f: weighted(apf, skip=f) for f in apf},
        }
        if "swap_drop" in next(iter(rows.values())):
            summary[name]["swap"] = {
                "drop_by_map_event_weighted": [weighted({f: r["swap_drop"][k] for f, r in rows.items()}) for k in range(N_MAPS)],
                "mean_drop_event_weighted": weighted({f: r["mean_swap_drop"] for f, r in rows.items()}),
                "recordings_with_positive_mean_drop": sum(r["mean_swap_drop"] > 0 for r in rows.values()),
            }

    def wstat(key):
        return sum(weight[f] * boot[key][f] for f in FOLDS)

    for name in swap_boot:
        drop = wstat(name) - wstat(name + "#swap")
        assert np.isclose(drop[0], summary[name]["swap"]["mean_drop_event_weighted"], atol=1e-12)
        summary[name]["swap"]["interval"] = interval(drop)

    ranges = {f: float(np.ptp([per[s][f]["ap"] for s in seeds])) for f in FOLDS}
    seed_range = {"seeds": seeds, "per_recording": ranges, "event_weighted_mean": weighted(ranges)}

    def compare(a, b):
        d = wstat(a) - wstat(b)
        assert np.isclose(d[0], summary[a]["ap_event_weighted"] - summary[b]["ap_event_weighted"], atol=1e-12)
        lo, hi = interval(d)
        return {
            "a": a, "b": b, "delta": float(d[0]), "interval": [lo, hi],
            "wins": sum(per[a][f]["ap"] > per[b][f]["ap"] for f in FOLDS), "recordings": len(FOLDS),
            "leave_one_out_delta": {f: summary[a]["leave_one_out_event_weighted"][f] - summary[b]["leave_one_out_event_weighted"][f] for f in FOLDS},
            "verdict": verdict(lo, hi, a, b),
        }

    comps = {f"main_vs_{c}": compare("main", c) for c in CONTROLS}
    if curve:
        comps["curve-0_vs_main-0"] = compare(CURVE_ARM, "main-0")
    need = len(FOLDS) - 1

    sw = summary["main"]["swap"]
    sensor = {
        "recordings_with_positive_mean_drop": sw["recordings_with_positive_mean_drop"],
        "criteria": {
            f"positive_mean_drop_on_at_least_{need}_of_{len(FOLDS)}": sw["recordings_with_positive_mean_drop"] >= need,
            "weighted_drop_lower_bound_positive": sw["interval"][0] > 0,
            "main_vs_hints_lower_bound_positive": comps["main_vs_hints"]["interval"][0] > 0,
        },
    }
    sensor["passed"] = all(sensor["criteria"].values())
    sensor["mixed"] = [k for k, v in sensor["criteria"].items() if not v] if any(sensor["criteria"].values()) and not sensor["passed"] else []
    sensor["no_hint_arm"] = (
        {"ran": True, "swap": summary[CURVE_ARM]["swap"], "vs_main_seed0": comps["curve-0_vs_main-0"]}
        if curve else {"ran": False}
    )

    def detector_vs(c):
        x = comps[f"main_vs_{c}"]
        crit = {
            "delta_positive": x["delta"] > 0,
            "lower_bound_positive": x["interval"][0] > 0,
            f"wins_at_least_{need}_of_{len(FOLDS)}": x["wins"] >= need,
            "lead_exceeds_weighted_seed_range": x["delta"] > seed_range["event_weighted_mean"],
        }
        return {"criteria": crit, "passed": all(crit.values())}

    det = {c: detector_vs(c) for c in MATCHED}
    full = {c: detector_vs(c) for c in FULL}
    detector = {
        "matched": det,
        "passed": all(v["passed"] for v in det.values()),
        "full_pool": full,
        "holds_against_full_pool": all(v["passed"] for v in full.values()),
    }
    if detector["passed"] and not detector["holds_against_full_pool"]:
        detector["note"] = "clears the matched controls only: report the full-pool comparison prominently and prefer the cheaper reference"
    elif not detector["passed"]:
        detector["note"] = "does not clear the matched controls"
    else:
        detector["note"] = "clears both matched and full-pool controls on these recordings"

    return {
        "stage": "folds",
        "tier": tier,
        "arms": arms,
        "main_seeds": seeds,
        "proxy_note": None if tier == 31 else "the fold ensemble has fewer seeds than the three-member final system and is a proxy for it",
        "primary_subset": "every row of a scored attack window plus every quiet row",
        "bootstrap": {"draws": draws, "seed": BOOT_SEED, "interval": list(INTERVAL),
                      "units": "whole scored attack windows and whole quiet windows, resampled separately within each recording",
                      "conditional_on": "these recordings and fitted models; excludes training variation"},
        "total_events": total,
        "recordings": rec_rows,
        "systems": summary,
        "seed_range": seed_range,
        "comparisons": comps,
        "decisions": {"sensor_value": sensor, "useful_detector": detector,
                      "note": "an interval that includes zero means no clear difference; project rules, not significance tests"},
        "greedy": greedy,
        "swap_unchanged_rows": unchanged,
        "ignored_score_files": ignored,
        "inputs": inputs,
    }


# ---------------------------------------------------------------- stage 2: calibrate


def threshold(neg: np.ndarray, budget: int) -> float:
    """Next float64 above the (budget+1)-th highest negative. Alarm at score >= threshold.
    Tied negatives stay together, so at most `budget` negatives alarm."""
    if not 0 <= budget < len(neg):
        raise ValueError(f"budget {budget} needs more than {len(neg)} negatives")
    return float(np.nextafter(np.sort(neg)[::-1][budget], np.inf))


def max_alarms(rate: Fraction, n_neg: int) -> int:
    return math.floor(rate * n_neg)


def alarm_counts(t: Truth, alarm: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Counts on primary rows (restricted to `mask`): events, loops, attribution and false alarms."""
    m = t.primary if mask is None else t.primary & mask
    neg = m & ~t.pos
    nwin = len(t.window_names)
    hit = np.bincount(t.window, weights=m & alarm & t.pos, minlength=nwin) > 0
    wrong = np.bincount(t.window, weights=m & (alarm != t.pos), minlength=nwin) > 0
    ev = np.zeros(nwin, bool)
    ev[t.window[m & t.scored]] = True
    qw = np.zeros(nwin, bool)
    qw[t.window[m & t.quiet]] = True
    qalert = np.bincount(t.window, weights=m & t.quiet & alarm, minlength=nwin) > 0
    return {
        "events_found": int((hit & ev).sum()), "events": int(ev.sum()),
        "exact_attribution": int((ev & ~wrong).sum()),
        "loops_found": int((m & t.pos & alarm).sum()), "loops": int((m & t.pos).sum()),
        "false_alarms": int((neg & alarm).sum()), "negatives": int(neg.sum()),
        "quiet_false_alarms": int((neg & t.quiet & alarm).sum()), "quiet_rows": int((m & t.quiet).sum()),
        "neighbor_false_alarms": int((neg & t.scored & alarm).sum()), "neighbor_rows": int((m & t.neighbor).sum()),
        "quiet_periods_alerted": int((qalert & qw).sum()), "quiet_periods": int(qw.sum()),
    }


def _read_json(path: Path, what: str) -> tuple[dict, str]:
    if not path.is_file():
        raise InputError(f"{what} is missing: run the earlier stage first")
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def stage_calibrate(data: Path, results: Path, tier: int) -> dict:
    folds, folds_sha = _read_json(results / OUTPUT["folds"], OUTPUT["folds"])
    if folds.get("stage") != "folds" or folds.get("tier") != tier:
        raise InputError(f"{OUTPUT['folds']} is not a tier-{tier} fold record")
    inputs: dict = {}
    t = load_truth(data, "validation", inputs)
    arms = {a: load_arm(results, t, a, inputs) for a in FINAL_ARMS}
    systems = {"main": ensemble(list(arms.values()))}
    for c in CONTROLS:
        systems[c] = {"margin": load_control(results, t, c, inputs), "swaps": None}
    p = t.primary
    neg = p & ~t.pos
    n_neg = int(neg.sum())
    budgets = {k: {"rate": f"{r.numerator}/{r.denominator}", "max_false_alarms": max_alarms(r, n_neg)} for k, r in BUDGETS.items()}
    out_sys = {}
    for name, s in systems.items():
        m = s["margin"]
        entry = {"members": FINAL_ARMS if name == "main" else [name], "ap": ap(t.pos[p], m[p]), "thresholds": {}}
        for k, b in budgets.items():
            thr = threshold(m[neg], b["max_false_alarms"])
            alarm = m >= thr
            counts = alarm_counts(t, alarm)
            assert counts["false_alarms"] <= b["max_false_alarms"]
            entry["thresholds"][k] = {"value": thr, "hex": thr.hex(), "validation": counts}
        if s["swaps"] is not None:
            entry["swap_ap"] = [ap(t.pos[p], s["swaps"][p, k]) for k in range(N_MAPS)]
        out_sys[name] = entry
    return {
        "stage": "calibrate",
        "tier": tier,
        "folds_sha256": folds_sha,
        "rule": "threshold = next float64 above the (budget+1)-th highest primary negative; alarm when score >= threshold; ties stay together; never average member cutoffs",
        "negatives": {"rows": n_neg, "quiet": int((neg & t.quiet).sum()), "neighbor": int((neg & t.scored).sum())},
        "positives": int((p & t.pos).sum()),
        "excluded_unscored_rows": int((~p).sum()),
        "budgets": budgets,
        "main_budget": MAIN_BUDGET,
        "systems": out_sys,
        "greedy": {a: greedy_report(arms[a], t) for a in FINAL_ARMS},
        "swap_unchanged_rows": {a: swap_unchanged(arms[a], t) for a in FINAL_ARMS},
        "inputs": inputs,
    }


# ---------------------------------------------------------------- stage 3: test


def best_recall(y: np.ndarray, s: np.ndarray, max_fp: int) -> dict:
    """Highest empirical ROC point with at most `max_fp` false positives (ties grouped). Descriptive."""
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
    tp, fp = np.cumsum(ys)[ends], np.cumsum(~ys)[ends]
    ok = np.flatnonzero(fp <= max_fp)
    i = ok[-1] if len(ok) else None
    found = int(tp[i]) if i is not None else 0
    return {"max_false_positives": max_fp, "loops_found": found, "loops": int(y.sum()),
            "loop_recall": found / int(y.sum()), "false_positives": int(fp[i]) if i is not None else 0}


def budget_status(false_alarms: int, rate: Fraction, n_neg: int) -> str:
    target = rate * n_neg
    if false_alarms <= math.floor(target):
        return "within"
    return "more_than_twice_target" if false_alarms > 2 * target else "miss"


def stage_test(data: Path, results: Path, tier: int) -> dict:
    folds, folds_sha = _read_json(results / OUTPUT["folds"], OUTPUT["folds"])
    cal, cal_sha = _read_json(results / OUTPUT["calibrate"], OUTPUT["calibrate"])
    if folds.get("tier") != tier or cal.get("tier") != tier:
        raise InputError(f"earlier stages were not run at tier {tier}")
    if cal.get("folds_sha256") != folds_sha:
        raise InputError(f"{OUTPUT['calibrate']} was made from a different {OUTPUT['folds']}")
    inputs: dict = {}
    t = load_truth(data, "test", inputs)
    arms = {a: load_arm(results, t, a, inputs) for a in FINAL_ARMS}
    systems = {"main": ensemble(list(arms.values()))}
    for c in CONTROLS:
        systems[c] = {"margin": load_control(results, t, c, inputs), "swaps": None}
    if set(cal["systems"]) != set(systems):
        raise InputError("threshold systems do not match the test systems")
    neg = ~t.pos
    n_neg = int(neg.sum())
    recs = sorted(set(t.recording))
    max_fp = max_alarms(BUDGETS[MAIN_BUDGET], n_neg)
    out_sys, alarms = {}, {}
    for name, s in systems.items():
        m = s["margin"]
        e = {"ap": ap(t.pos, m), "roc_point": best_recall(t.pos, m, max_fp), "at_validation_threshold": {}}
        for k, rate in BUDGETS.items():
            rec = cal["systems"][name]["thresholds"][k]
            thr = float.fromhex(rec["hex"])
            if thr != rec["value"]:
                raise InputError(f"threshold {name}/{k}: value and hex disagree")
            a = m >= thr
            alarms[name, k] = a
            c = alarm_counts(t, a)
            c["threshold"] = thr
            c["status"] = budget_status(c["false_alarms"], rate, n_neg)
            c["per_recording"] = {r: alarm_counts(t, a, t.recording == r) for r in recs}
            if s["swaps"] is not None:
                c["swaps"] = [alarm_counts(t, s["swaps"][:, j] >= thr) for j in range(N_MAPS)]
            e["at_validation_threshold"][k] = c
        if s["swaps"] is not None:
            e["swap_ap"] = [ap(t.pos, s["swaps"][:, j]) for j in range(N_MAPS)]
        e["leave_one_recording_out"] = {
            r: {"ap": ap(t.pos[t.recording != r], m[t.recording != r]),
                **{k: alarm_counts(t, alarms[name, k], t.recording != r) for k in BUDGETS}}
            for r in recs
        }
        out_sys[name] = e

    # greedy decisions of each member and their majority
    votes = np.sum([arms[a]["greedy"] == "attack" for a in FINAL_ARMS], axis=0)
    greedy = {a: greedy_report(arms[a], t) | {"decisions": alarm_counts(t, arms[a]["greedy"] == "attack")} for a in FINAL_ARMS}
    greedy["majority"] = alarm_counts(t, votes * 2 > len(FINAL_ARMS))

    def hits(a):
        h = np.bincount(t.window, weights=a & t.pos, minlength=len(t.window_names)) > 0
        ev = np.zeros(len(h), bool)
        ev[t.window[t.scored]] = True
        return h & ev, ev

    paired = {}
    for c in CONTROLS:
        paired[c] = {}
        for k in BUDGETS:
            hm, ev = hits(alarms["main", k])
            hc, _ = hits(alarms[c, k])
            sm = out_sys["main"]["at_validation_threshold"][k]["status"]
            sc = out_sys[c]["at_validation_threshold"][k]["status"]
            paired[c][k] = {
                "both": int((hm & hc).sum()), "main_only": int((hm & ~hc).sum()),
                "control_only": int((~hm & hc).sum()), "neither": int((ev & ~hm & ~hc).sum()),
                "equal_budget_comparison_allowed": sm == "within" and sc == "within",
                "leave_one_recording_out_event_difference": {
                    r: out_sys["main"]["leave_one_recording_out"][r][k]["events_found"]
                    - out_sys[c]["leave_one_recording_out"][r][k]["events_found"] for r in recs},
            }

    order = np.arange(len(t))
    rows = [[t.ids[i], t.recording[i], t.window_names[t.window[i]], t.loop[i], "attack" if t.pos[i] else "normal",
             *(float(systems[s]["margin"][i]) for s in systems), *(arms[a]["greedy"][i] for a in FINAL_ARMS)] for i in order]
    return {
        "stage": "test",
        "tier": tier,
        "label": "a second look at known historical recordings; not production alerts per hour, not a fresh generalization win, not onset accuracy",
        "folds_sha256": folds_sha,
        "thresholds_sha256": cal_sha,
        "counts": {"rows": len(t), "positives": int(t.pos.sum()), "negatives": n_neg,
                   "quiet": int((neg & t.quiet).sum()), "neighbor": int((neg & t.scored).sum()),
                   "events": len(np.unique(t.window[t.scored])), "quiet_periods": len(np.unique(t.window[t.quiet])),
                   "recordings": recs},
        "roc_note": "the ROC point uses test labels; descriptive only, never a deployed cutoff",
        "systems": out_sys,
        "paired_events": paired,
        "greedy": greedy,
        "swap_unchanged_rows": {a: swap_unchanged(arms[a], t) for a in FINAL_ARMS},
        "scores": {"columns": ["example_id", "recording", "window_id", "loop", "label", *systems, *(f"greedy:{a}" for a in FINAL_ARMS)],
                   "rows": rows},
        "inputs": inputs,
    }


# ---------------------------------------------------------------- CLI


def run(stage: str, data: Path, results: Path, tier: int) -> Path:
    if tier not in TIER_ARMS:
        raise InputError(f"tier must be one of {sorted(TIER_ARMS)}")
    later = STAGES[STAGES.index(stage):]
    for s in later:
        if (results / OUTPUT[s]).exists():
            raise InputError(f"{OUTPUT[s]} already exists: {stage} would rewrite a locked record")
    out = {"folds": stage_folds, "calibrate": stage_calibrate, "test": stage_test}[stage](data, results, tier)
    path = results / OUTPUT[stage]
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)
    return path


def main(argv=None) -> int:
    ap_ = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap_.add_argument("stage", choices=STAGES)
    ap_.add_argument("--data", type=Path, required=True)
    ap_.add_argument("--results", type=Path, required=True)
    ap_.add_argument("--tier", type=int, required=True, choices=sorted(TIER_ARMS))
    a = ap_.parse_args(argv)
    try:
        path = run(a.stage, a.data, a.results, a.tier)
    except InputError as e:
        print(f"v2_metrics {a.stage}: {e}", file=sys.stderr)
        return 2
    print(f"wrote {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
