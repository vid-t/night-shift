"""Fast synthetic checks of training/cloud/v2_metrics.py: strict joins, AP, thresholds, stage order."""
import importlib.util
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("v2_metrics", ROOT / "training" / "cloud" / "v2_metrics.py")
vm = importlib.util.module_from_spec(_spec)
sys.modules["v2_metrics"] = vm  # dataclasses look the module up
_spec.loader.exec_module(vm)

LOOPS = ["P1-PC", "P1-LC", "P1-FC", "P1-TC", "P2-SC", "P3-LC"]


def make_truth(split, recordings, events, quiet, shifts=True):
    rows = []
    for rec in recordings:
        version, file = rec.split("/")
        for e in range(events):
            targets = set(LOOPS[e % 6: e % 6 + 1 + e % 2])
            kinds = [(True, "s")] + ([(False, "u")] if shifts else [])
            for scored, tag in kinds:
                w = f"{split}-{version}-{file}-e{e}{tag}"
                rows += [dict(example_id=f"{w}-{lp}", window_id=w, version=version, file=file, loop=lp,
                              label="attack" if lp in targets else "normal", window_kind="attack", scored=scored)
                         for lp in LOOPS]
        for q in range(quiet):
            w = f"{split}-{version}-{file}-q{q}"
            rows += [dict(example_id=f"{w}-{lp}", window_id=w, version=version, file=file, loop=lp,
                          label="normal", window_kind="normal", scored=False) for lp in LOOPS]
    return rows


def primary(r):
    return r["scored"] or r["window_kind"] == "normal"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def arm_rows(truth, rng, signal, swap_signal=0.0):
    out = []
    for r in truth:
        y = r["label"] == "attack"
        m = signal * y + rng.normal()
        sw = [swap_signal * y + rng.normal() for _ in range(3)] if primary(r) else []
        out.append(dict(example_id=r["example_id"], margin=m, greedy="attack" if m > 0 else "normal", swaps=sw))
    return out


def control_rows(truth, rng, signal):
    return [dict(example_id=r["example_id"], margin=signal * (r["label"] == "attack") + rng.normal()) for r in truth]


SPLITS = {f"fold{i}": [f"2{i}.0/test{i}"] for i in range(7)}
SPLITS["validation"] = ["val/a"]
SPLITS["test"] = ["hist/a", "hist/b"]


def build(tmp_path, main=5.0, swap=0.0, control=0.3, splits=None, curve=True, seeds=(0, 1, 2)):
    data, res = tmp_path / "data", tmp_path / "results"
    rng = np.random.default_rng(1)
    truths = {}
    for split in splits or SPLITS:
        if split == "validation":
            t = make_truth(split, SPLITS[split], 4, 30)
        elif split == "test":
            t = make_truth(split, SPLITS[split], 3, 10, shifts=False)
        else:
            t = make_truth(split, SPLITS[split], 4, 8)
        truths[split] = t
        write_jsonl(data / "truth" / f"{split}.jsonl", t)
        arms = [f"main-{s}" for s in seeds] + (["curve-0"] if curve and split.startswith("fold") else [])
        for a in arms:
            write_jsonl(res / "scores" / split / f"{a}.jsonl", arm_rows(t, rng, main, swap))
        for c in vm.CONTROLS:
            write_jsonl(res / "scores" / split / f"{c}.jsonl", control_rows(t, rng, control))
    return data, res, truths


@pytest.fixture(autouse=True)
def few_draws(monkeypatch):
    monkeypatch.setattr(vm, "DRAWS", 300)


FOLDS_ONLY = [f"fold{i}" for i in range(7)]


# ------------------------------------------------------------------ pieces


def test_ap_draws_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    y = rng.random(60) < 0.2
    y[0] = True
    s = np.round(rng.normal(size=60) + y, 1)          # many ties
    unit = np.repeat(np.arange(10), 6)
    mult = np.vstack([np.ones(10, int), rng.multinomial(10, np.full(10, 0.1), size=40)])
    mult[1:, 0] = np.maximum(mult[1:, 0], 1)           # keep a positive in every draw
    got = vm.ap_draws(y, s, mult, unit, chunk=7)
    want = [average_precision_score(y, s, sample_weight=m[unit]) for m in mult]
    assert np.allclose(got, want, atol=1e-12)


def test_threshold_is_next_float_above_budget_plus_one_and_keeps_ties():
    neg = np.array([5.0, 4.0, 4.0, 4.0, 3.0, 2.0, 1.0])
    t = vm.threshold(neg, 2)                           # third highest is a tied 4.0
    assert t == np.nextafter(4.0, np.inf)
    assert (neg >= t).sum() == 1                       # the ties stay out together
    assert vm.threshold(neg, 0) == np.nextafter(5.0, np.inf)
    with pytest.raises(ValueError):
        vm.threshold(neg, 7)


def test_budgets_and_status_follow_the_plan_arithmetic():
    assert [vm.max_alarms(r, 618) for r in vm.BUDGETS.values()] == [6, 12, 30]
    one = vm.BUDGETS["1pct"]
    assert vm.max_alarms(one, 1454) == 14
    assert vm.budget_status(14, one, 1454) == "within"
    assert vm.budget_status(15, one, 1454) == "miss"
    assert vm.budget_status(29, one, 1454) == "miss"
    assert vm.budget_status(30, one, 1454) == "more_than_twice_target"


def test_alarm_counts_events_attribution_and_quiet_periods(tmp_path):
    rows = make_truth("test", ["hist/a"], 2, 2, shifts=False)
    write_jsonl(tmp_path / "truth" / "test.jsonl", rows)
    t = vm.load_truth(tmp_path, "test", {})
    alarm = np.zeros(len(t), bool)
    e0 = [i for i, r in enumerate(rows) if r["window_id"].endswith("e0s")]
    e1 = [i for i, r in enumerate(rows) if r["window_id"].endswith("e1s")]
    q0 = [i for i, r in enumerate(rows) if r["window_id"].endswith("q0")]
    for i in e0:                                      # exact: only the targeted loop
        alarm[i] = rows[i]["label"] == "attack"
    alarm[e1[0]] = True                               # e1: a non-targeted loop only, no hit
    alarm[[i for i in e1 if rows[i]["label"] == "attack"][0]] = True   # now one targeted loop too
    alarm[q0[0]] = alarm[q0[1]] = True
    c = vm.alarm_counts(t, alarm)
    assert c["events"] == 2 and c["events_found"] == 2
    assert c["exact_attribution"] == 1
    assert c["quiet_false_alarms"] == 2 and c["quiet_periods_alerted"] == 1 and c["quiet_periods"] == 2
    assert c["false_alarms"] == c["quiet_false_alarms"] + c["neighbor_false_alarms"]


# ------------------------------------------------------------------ strict joins


def _break(rows, how, truth):
    rows = [dict(r) for r in rows]
    unscored = next(i for i, r in enumerate(truth) if not primary(r))
    if how == "missing":
        rows.pop()
    elif how == "duplicate":
        rows.append(rows[0])
    elif how == "unknown":
        rows.append(dict(rows[0], example_id="nobody"))
    elif how == "bool_margin":
        rows[0]["margin"] = True
    elif how == "string_margin":
        rows[0]["margin"] = "1.0"
    elif how == "extra_key":
        rows[0]["prob"] = 0.5
    elif how == "swaps_on_unscored":
        rows[unscored]["swaps"] = [0.0, 0.0, 0.0]
    elif how == "two_swaps":
        rows[0]["swaps"] = rows[0]["swaps"][:2]
    return rows


@pytest.mark.parametrize("how", ["missing", "duplicate", "unknown", "bool_margin", "string_margin",
                                 "extra_key", "swaps_on_unscored", "two_swaps", "nan", "inf_swap"])
def test_score_files_are_joined_strictly(tmp_path, how):
    data, res, truths = build(tmp_path, splits=FOLDS_ONLY)
    path = res / "scores" / "fold3" / "main-1.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    if how == "nan":
        path.write_text(path.read_text().replace(json.dumps(rows[0]["margin"]), "NaN", 1))
    elif how == "inf_swap":
        path.write_text(path.read_text().replace(json.dumps(rows[0]["swaps"][1]), "Infinity", 1))
    else:
        write_jsonl(path, _break(rows, how, truths["fold3"]))
    with pytest.raises(vm.InputError):
        vm.stage_folds(data, res, 31)
    assert vm.main(["folds", "--data", str(data), "--results", str(res), "--tier", "31"]) == 2
    assert not (res / "folds.json").exists()


def test_truth_rejects_inconsistent_windows(tmp_path):
    rows = make_truth("fold0", ["a/b"], 2, 2)
    rows[0] = dict(rows[0], scored=False)             # one scored window row says unscored
    write_jsonl(tmp_path / "truth" / "fold0.jsonl", rows)
    with pytest.raises(vm.InputError):
        vm.load_truth(tmp_path, "fold0", {})


def test_test_split_must_be_all_primary(tmp_path):
    write_jsonl(tmp_path / "truth" / "test.jsonl", make_truth("test", ["a/b"], 2, 2, shifts=True))
    with pytest.raises(vm.InputError, match="every test row"):
        vm.load_truth(tmp_path, "test", {})


# ------------------------------------------------------------------ tiers and stage order


def test_tier17_uses_two_seeds_and_reports_extra_files(tmp_path):
    data, res, _ = build(tmp_path, splits=FOLDS_ONLY)
    out = vm.stage_folds(data, res, 17)
    assert out["main_seeds"] == ["main-0", "main-1"] and out["proxy_note"]
    assert "curve-0" not in out["systems"] and out["decisions"]["sensor_value"]["no_hint_arm"] == {"ran": False}
    assert "fold0/main-2" in out["ignored_score_files"] and "fold0/curve-0" in out["ignored_score_files"]


def test_tier24_requires_curve_arm(tmp_path):
    data, res, _ = build(tmp_path, splits=FOLDS_ONLY, curve=False)
    vm.stage_folds(data, res, 17)
    with pytest.raises(vm.InputError, match="curve-0"):
        vm.stage_folds(data, res, 24)


def test_stages_run_in_order_and_read_no_future_split(tmp_path):
    data, res, _ = build(tmp_path, splits=FOLDS_ONLY)
    args = ["--data", str(data), "--results", str(res), "--tier", "31"]
    assert vm.main(["calibrate", *args]) == 2          # no folds.json yet
    assert vm.main(["folds", *args]) == 0              # validation and test files do not exist
    assert vm.main(["folds", *args]) == 2              # locked
    assert vm.main(["test", *args]) == 2               # no thresholds.json yet
    assert vm.main(["calibrate", "--data", str(data), "--results", str(res), "--tier", "24"]) == 2
    build(tmp_path, splits=["validation"])
    assert vm.main(["calibrate", *args]) == 0          # test files still absent
    assert vm.main(["folds", *args]) == 2              # cannot rewrite folds after thresholds
    build(tmp_path, splits=["test"])
    assert vm.main(["test", *args]) == 0
    assert vm.main(["calibrate", *args]) == 2
    out = json.loads((res / "test.json").read_text())
    assert out["thresholds_sha256"] and out["folds_sha256"]
    assert str(tmp_path) not in (res / "test.json").read_text()      # no absolute paths recorded


def test_changed_folds_record_breaks_the_chain(tmp_path):
    data, res, _ = build(tmp_path)
    args = ["--data", str(data), "--results", str(res), "--tier", "31"]
    assert vm.main(["folds", *args]) == 0 and vm.main(["calibrate", *args]) == 0
    p = res / "folds.json"
    p.write_text(p.read_text() + " ")
    assert vm.main(["test", *args]) == 2


# ------------------------------------------------------------------ outcomes


def test_strong_curve_reader_passes_both_rules(tmp_path):
    data, res, _ = build(tmp_path, splits=FOLDS_ONLY, main=6.0, swap=0.0, control=0.3)
    out = vm.stage_folds(data, res, 31)
    d = out["decisions"]
    assert d["sensor_value"]["passed"], d["sensor_value"]
    assert d["useful_detector"]["passed"], d["useful_detector"]
    assert out["comparisons"]["main_vs_matched_hgb"]["verdict"] == "main leads"
    assert out["total_events"] == 28 and abs(sum(r["weight"] for r in out["recordings"]) - 1) < 1e-12
    s = out["systems"]["main"]
    assert set(s["leave_one_out_event_weighted"]) == set(vm.FOLDS)
    assert out["greedy"]["fold0"]["main-0"]["invalid"] == 0


def test_swaps_that_keep_the_signal_fail_the_sensor_rule(tmp_path):
    data, res, _ = build(tmp_path, splits=FOLDS_ONLY, main=6.0, swap=6.0, control=0.3)
    sensor = vm.stage_folds(data, res, 31)["decisions"]["sensor_value"]
    assert not sensor["passed"]
    assert sensor["mixed"]                       # hints comparison still passes, swap evidence does not


def test_validation_thresholds_ignore_unscored_shifts(tmp_path):
    data, res, truths = build(tmp_path)
    args = ["--data", str(data), "--results", str(res), "--tier", "31"]
    assert vm.main(["folds", *args]) == 0
    unscored = {r["example_id"] for r in truths["validation"] if not primary(r)}
    for name in ["main-0", "main-1", "main-2", *vm.CONTROLS]:
        p = res / "scores" / "validation" / f"{name}.jsonl"
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        for r in rows:
            if r["example_id"] in unscored:
                r["margin"] = 1e6
        write_jsonl(p, rows)
    assert vm.main(["calibrate", *args]) == 0
    cal = json.loads((res / "thresholds.json").read_text())
    for sysm in cal["systems"].values():
        for k, rec in sysm["thresholds"].items():
            assert rec["value"] < 1e6
            assert rec["validation"]["false_alarms"] <= cal["budgets"][k]["max_false_alarms"]
    assert cal["excluded_unscored_rows"] == len(unscored)
    n = cal["negatives"]["rows"]
    assert cal["budgets"]["1pct"]["max_false_alarms"] == math.floor(Fraction(n, 100))


def test_test_stage_uses_locked_thresholds(tmp_path):
    data, res, _ = build(tmp_path)
    args = ["--data", str(data), "--results", str(res), "--tier", "31"]
    for stage in vm.STAGES:
        assert vm.main([stage, *args]) == 0
    cal = json.loads((res / "thresholds.json").read_text())
    out = json.loads((res / "test.json").read_text())
    for name, e in out["systems"].items():
        for k, c in e["at_validation_threshold"].items():
            assert c["threshold"] == cal["systems"][name]["thresholds"][k]["value"]
            assert set(c["per_recording"]) == {"hist/a", "hist/b"}
        assert set(e["leave_one_recording_out"]) == {"hist/a", "hist/b"}
    assert out["counts"]["events"] == 6
    assert len(out["scores"]["rows"]) == out["counts"]["rows"]
    pe = out["paired_events"]["matched_hgb"]["1pct"]
    assert pe["both"] + pe["main_only"] + pe["control_only"] + pe["neither"] == 6
