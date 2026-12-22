"""The record of the retrain, runs/v2/. Reads only committed files: no data build, no graphics card.

The chain: files.tar.gz and campaign/ -> recount.py -> results.json -> tables.py, figures.py and
demo/build_v2.py -> RESULTS.md, figures/, demo/data/v2.json -> the README and part 6 of the demo page.
Each link is checked here, so a number cannot drift in one place only.
"""
import importlib.util
import json
import re
import sys
import tarfile
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
V2 = REPO / "runs" / "v2"
MINUS = "\u2212"


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem + "_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def results():
    return json.loads((V2 / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def readme():
    return (REPO / "README.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- the chain


def test_recount_reproduces_the_campaign_and_results_json(capsys):
    """Scores the saved files with the campaign's code; stops on any difference to its three reports,
    to the hashes it froze before the historical test, or to the committed results.json."""
    assert load(V2 / "recount.py").main(["--check"]) == 0
    out = capsys.readouterr().out
    for name in ("folds.json", "thresholds.json", "test.json"):
        assert f"{name}: recounted, equal to the campaign's report" in out
    assert "48 files match the hashes frozen before the historical test" in out


@pytest.mark.parametrize("script", ["runs/v2/tables.py", "runs/v2/figures.py", "demo/build_v2.py"])
def test_generated_files_are_up_to_date(script):
    assert load(REPO / script).main(["--check"]) == 0


def test_the_archive_holds_scores_labels_and_records_only():
    with tarfile.open(V2 / "files.tar.gz") as tar:
        names = tar.getnames()
    assert {n.split("/")[0] for n in names} == {"scores", "truth", "fits"}
    assert all(n.endswith((".json", ".jsonl")) for n in names), "no weights, no logs"
    assert sum(n.endswith("/fit.json") for n in names) == 45  # 31 study runs and 14 timing pilots


def test_nothing_names_the_rented_machine():
    secret = re.compile(rb"computeinstance|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|/home/|/Users/|ssh-|BEGIN [A-Z ]*KEY")
    for path in [*V2.glob("campaign/*.json"), V2 / "results.json", V2 / "checks" / "same_rows.json"]:
        assert not secret.search(path.read_bytes()), path.name
    assert not (V2 / "campaign" / "budget.json").exists()
    with tarfile.open(V2 / "files.tar.gz") as tar:
        for member in tar.getmembers():
            if member.name.startswith("fits/"):
                assert not secret.search(tar.extractfile(member).read()), member.name


# ---------------------------------------------------------------- what the README states


def test_the_study_says_what_the_readme_says(results):
    T, H, X = results["training"], results["held_out"], results["historical"]
    assert T["finished"] == T["runs"] == 31 and T["healthy"] == T["health_checks"] and T["resumes"] == 0
    assert T["lowest_separation"] > T["warning_below"] and T["highest_weak_share"] == 0
    assert T["encoder_rates"] == [2e-05] and T["final_runs_share_start_weights"] and T["final_runs_share_rows"]
    assert all(f["reload_max_abs_diff"] == 0 for f in T["fits"])
    assert H["rules"] == {"curves_matter": True, "better_detector": False, "detail": H["rules"]["detail"]}
    clear = [k for k, c in H["comparisons"].items() if k.startswith("main_vs_") and c["verdict"] != "no clear difference"]
    assert clear == ["main_vs_hints"], "only the lead over the features-only control is clear"
    assert H["swap"]["main"]["recordings_with_a_drop"] == len(H["recordings"]) == 7
    ours, boost = X["systems"]["main"]["1pct"], X["systems"]["matched_hgb"]["1pct"]
    assert boost["events_found"] > ours["events_found"] and boost["false_alarms"] == ours["false_alarms"]
    assert [k for k, s in X["systems"].items() if s["1pct"]["status"] != "within"] == ["matched_rocket", "full_rocket", "hints"]
    # "Whatever number of false alarms is allowed, gradient boosting finds at least as many attacks."
    assert all(b[2] >= a[2] for a, b in zip(X["tradeoff"]["main"], X["tradeoff"]["matched_hgb"]))
    same = results["same_rows"]
    assert same["repeats"]["largest_difference_to_the_campaign_scores"] == {"hgb": 0.0, "rocket": 0.0}
    assert same["repeats"]["identical_across_seeds"] == {"hgb": True, "xgb": True, "rocket": False}
    assert same["systems"]["xgb_raw"]["clear_difference"] and not same["systems"]["xgb"]["clear_difference"]


def test_readme_tables_are_copied_from_results_md(readme):
    """Every row of a results table in the README stands word for word in the generated RESULTS.md."""
    part = readme[readme.index("\n## Results\n"):readme.index("\n## Recount every number yourself\n")]
    generated = set((V2 / "RESULTS.md").read_text(encoding="utf-8").splitlines())
    rows = [line for line in part.splitlines() if line.startswith("| ")]
    assert len(rows) >= 25
    missing = [line for line in rows if line not in generated]
    assert not missing, missing


def test_readme_sentences_match_the_record(readme, results):
    T, H, X, S, C = (results[k] for k in ("training", "held_out", "historical", "same_rows", "cost"))
    sys_, one = X["systems"], [X["single_runs"][k] for k in ("main-0", "main-1", "main-2")]
    paired, missed, swap = X["attack_by_attack"]["matched_hgb"], X["missed_by_night_shift"], H["swap"]["main"]
    limit = X["false_alarm_limit"]["1pct"]
    loops = X["loops"]
    facts = [
        f'gradient boosting trained on the same rows finds {sys_["matched_hgb"]["1pct"]["events_found"]} of {X["attacks"]} attacks and Night Shift finds {sys_["main"]["1pct"]["events_found"]}, with {sys_["main"]["1pct"]["false_alarms"]} false alarms each',
        f'All {T["runs"]} training runs finished, and the curve encoder passed all {T["health_checks"]:,} health checks',
        f'falls from {H["systems"]["main"]["ap"]:.3f} to {swap["swapped_ap"]:.3f}',
        f'found {one[0]["attacks_found"]}, {one[1]["attacks_found"]} and {one[2]["attacks_found"]} attacks',
        f'It found {sys_["full_hgb"]["1pct"]["events_found"]} of {X["attacks"]} attacks with {sys_["full_hgb"]["1pct"]["false_alarms"]} false alarms',
        f'{T["fits"][0]["train_rows"]:,} of {S["rows"]["all"]["training_rows"]:,}, of them {T["fits"][0]["attack_rows"]} attacked',
        f'The lowest of {T["health_checks"]:,} readings was {T["lowest_separation"]:.3f}; the warning level is {T["warning_below"]:.2f}',
        f'{T["updates"]:,} updates in all',
        f'hashed {results["checks"]["frozen_before_the_historical_test"]["files"]} files',
        f'The drop is {swap["drop"]:.3f} (95% range {swap["interval"][0]:.3f} to {swap["interval"][1]:.3f})',
        f'scores {H["systems"]["hints"]["ap"]:.3f}. Night Shift leads it by {H["comparisons"]["main_vs_hints"]["delta"]:.3f}',
        f'scores {H["systems"]["curve-0"]["ap"]:.3f}. The same run with them scores {H["systems"]["main-0"]["ap"]:.3f}',
        f'score {H["systems"]["main-0"]["ap"]:.3f}, {H["systems"]["main-1"]["ap"]:.3f} and {H["systems"]["main-2"]["ap"]:.3f}. On an average recording they differ by {H["seed_range"]:.3f}',
        f'Gradient boosting gains {H["systems"]["full_hgb"]["ap"] - H["systems"]["matched_hgb"]["ap"]:.3f} and MiniRocket {H["systems"]["full_rocket"]["ap"] - H["systems"]["matched_rocket"]["ap"]:.3f} from all rows',
        f'{H["attacks"]} attacks, {H["rows"]:,} scored rows, {H["attacked_rows"]} of them attacked',
        f'{X["attacks"]} attacks, {X["attacked_loops"]} attacked rows and {X["normal_rows"]:,} normal rows from four recordings',
        f'at most {X["calibration"]["allowed_false_alarms"]} of {X["calibration"]["normal_rows"]} normal rows alarm',
        f'Both found {paired["both"]} attacks. Night Shift alone found {paired["night_shift_only"]}, gradient boosting alone {paired["other_only"]}',
        f'p = {paired["sign_test_p"]:.3f}',
        f'found {sys_["main"]["per_recording"]["20.07/test2"]["attacks_found"]} of {sys_["main"]["per_recording"]["20.07/test2"]["attacks"]} attacks and gradient boosting {sys_["matched_hgb"]["per_recording"]["20.07/test2"]["attacks_found"]} of 10',
        f'{loops["P1-PC"]["main"]} of {loops["P1-PC"]["attacked"]} attacked boiler-pressure windows against {loops["P1-PC"]["matched_hgb"]}, {loops["P1-LC"]["main"]} of {loops["P1-LC"]["attacked"]} boiler-level windows against {loops["P1-LC"]["matched_hgb"]}, and {loops["P3-LC"]["main"]} of {loops["P3-LC"]["attacked"]} water-level windows against {loops["P3-LC"]["matched_hgb"]}',
        f'Of the {missed["attacks"]} attacks Night Shift missed, {missed["with_a_positive_score"]} had',
        f'finds {sys_["main"]["2pct"]["events_found"]} attacks with {sys_["main"]["2pct"]["false_alarms"]} false alarms',
        f'at {limit} false alarms, Night Shift finds {X["tradeoff"]["main"][limit][2]} attacks and gradient boosting {X["tradeoff"]["matched_hgb"][limit][2]}',
        f'{sys_["main"]["ap"]:.3f} against {sys_["matched_hgb"]["ap"]:.3f}',
        f'same plain answer on {X["plain_answers"]["same_in_all_three_runs"]:,} of {X["plain_answers"]["rows"]:,} rows',
        f'losses are {T["fits"][0]["train_loss"][-1]:.3f}, {T["fits"][1]["train_loss"][-1]:.3f} and {T["fits"][2]["train_loss"][-1]:.3f}',
        f'Training makes {T["fits"][0]["updates"]:,} small updates',
        f'it falls to {S["systems"]["xgb_raw"]["held_out_ap"]:.3f}',
        f'XGBoost with default settings also finds {S["systems"]["xgb"]["attacks_found"]} attacks',
        f'took {C["campaign_hours"]:.1f} hours on one rented H200, about {C["campaign_usd"]:.0f} US dollars at {C["hourly_usd"]:.2f} an hour. The whole day cost about {C["whole_day_usd"]:.0f} dollars',
        f'hold {sys_["main"]["per_recording"]["20.07/test2"]["attacks"] + sys_["main"]["per_recording"]["23.05/hai-test1"]["attacks"]} of the {X["attacks"]} test attacks',
    ]
    missing = [f for f in facts if f not in readme]
    assert not missing, missing


def test_readme_figures_exist(readme):
    paths = re.findall(r'(?:src|srcset)="(runs/v2/figures/[^"]+)"', readme)
    assert len(paths) == 16 and len(set(paths)) == 16
    assert {Path(p).name for p in paths} == {p.name for p in (V2 / "figures").glob("*.svg")}
    for p in paths:
        text = (REPO / p).read_text(encoding="utf-8")
        assert text.startswith("<svg ") and "<title>" in text


# ---------------------------------------------------------------- part 6 of the demo page


class Bound(HTMLParser):
    """Collects every element bound to v2.json: (path, attributes, static text)."""

    def __init__(self):
        super().__init__()
        self.found, self.open = [], None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "data-v" in a:
            assert self.open is None, "nested data-v"
            self.open = [a, ""]

    def handle_data(self, data):
        if self.open:
            self.open[1] += data

    def handle_endtag(self, tag):
        if self.open and tag == "span":
            self.found.append(tuple(self.open))
            self.open = None


def test_page_fallbacks_equal_their_bound_values():
    """The page prints the static text when v2.json cannot be loaded. It must say the same as the file."""
    data = json.loads((REPO / "demo" / "data" / "v2.json").read_text(encoding="utf-8"))
    parser = Bound()
    parser.feed((REPO / "demo" / "index.html").read_text(encoding="utf-8"))
    assert len(parser.found) >= 80
    for attrs, text in parser.found:
        value = data
        for key in attrs["data-v"].split("."):
            value = value[int(key)] if isinstance(value, list) else value[key]
        assert isinstance(value, (int, float)) and not isinstance(value, bool), attrs["data-v"]
        body = f"{abs(value):.{int(attrs['data-d'])}f}" if "data-d" in attrs else f"{abs(value):,}"
        sign = MINUS if value < 0 else "+" if "data-sign" in attrs else ""
        assert text == sign + body, (attrs["data-v"], text, sign + body)


def test_page_data_matches_the_record(results):
    data = json.loads((REPO / "demo" / "data" / "v2.json").read_text(encoding="utf-8"))
    X = results["historical"]
    assert [s["found"] for s in data["test"]["systems"]] == [X["systems"][k]["1pct"]["events_found"]
                                                             for k in ("main", "matched_hgb", "matched_rocket", "full_hgb", "full_rocket", "hints")]
    assert data["repeats"][0]["found"] == [X["single_runs"][k]["attacks_found"] for k in ("main-0", "main-1", "main-2")]
    assert len(data["training"]["separation"]) == results["training"]["runs"]
    assert sum(len(run) for run in data["training"]["separation"]) == results["training"]["health_checks"]
    paired = data["test"]["paired"]
    assert paired["ours_only"] + paired["other_only"] == 18 and paired["p"] < 0.01   # "18 tosses ... less than once in a hundred"
