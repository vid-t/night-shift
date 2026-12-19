"""A rehearsal exercises the real CLI, with only the training subset of a pinned fold."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/cloud"))
import v2_rehearsal as rehearsal


@pytest.fixture
def simulate(tmp_path, monkeypatch):
    data = tmp_path / "data"
    results = tmp_path / "results"
    trace = []

    def verify(root, parts):
        assert root == data and parts == ["fit/fold0"]
        return {"files": {"fit/fold0/train.jsonl": "train", "inputs/fold0.jsonl": "held"}}

    monkeypatch.setattr(rehearsal.v2_data, "verify", verify)

    monkeypatch.setattr(rehearsal, "challenge_guard", lambda _: None)
    monkeypatch.setattr(rehearsal, "verify_schedule", lambda path, n: {})

    def invoke(change=None):
        def worker(cmd, **kwargs):
            assert cmd[3] == "fit" and "--pilot" not in cmd and "--inputs" not in cmd
            assert cmd[cmd.index("--data") + 1] == str(data / "fit/fold0")
            work = Path(cmd[cmd.index("--work") + 1])
            step = int(cmd[cmd.index("--stop-after") + 1])
            resume = "--resume" in cmd
            assert resume == (work / "recovery.pt").is_file()
            trace.append((work.name, step, resume))
            work.mkdir(exist_ok=resume)
            (work / "recovery.pt").write_bytes(b"dummy")
            pause = dict(step=step, deterministic=True, digests={k: k for k in ("encoder", "projector", "lora")},
                         recovery_sha256=rehearsal.v2_data.file_sha256(work / "recovery.pt"),
                         monitor_margins=[{"margin": 0.} for _ in range(8)])
            probes = [dict(step=s, pair_median=.6, tv10=0., n=256, status="healthy") for s in [0, 250, 500] if s <= step]
            if change:
                change(work, pause, probes)
            (work / "health.jsonl").write_text("".join(json.dumps(r) + "\n" for r in probes))
            (work / "paused.json").write_text(json.dumps(pause))

        monkeypatch.setattr(rehearsal.subprocess, "run", worker)
        rehearsal.run(data, results, "fold0")

    return invoke, trace, results


def test_rehearsal_keeps_full_schedule_and_checks_resume(simulate):
    invoke, trace, results = simulate
    invoke()
    assert trace == [("repeat-a", 25, False), ("repeat-b", 25, False), ("continuous", 500, False),
                     ("restored", 250, False), ("restored", 500, True)]
    report = json.loads((results / "rehearsal.json").read_text())
    assert report["data"] == {"fit/fold0/train.jsonl": "train"}
    assert set(report["health"]) == {"0", "250", "500"}
    assert report["monitor_rows"] == 8
    with pytest.raises(FileExistsError):
        invoke()


@pytest.mark.parametrize("bad", ["weights", "margins", "weak", "missing", "nan", "duplicate", "stale", "promoted"])
def test_no_report_on_failure(simulate, bad):
    invoke, _, results = simulate

    def tamper(work, pause, probes):
        if work.name != "restored" or pause["step"] < 500:
            return
        if bad == "weights":
            pause["digests"]["encoder"] = "different"
        elif bad == "margins":
            pause["monitor_margins"][2]["margin"] = 1.
        elif bad == "weak":
            probes[-1].update(tv10=.2, status="warning")
        elif bad == "missing":
            probes.pop()
        elif bad == "nan":
            probes[1]["pair_median"] = float("nan")
        elif bad == "duplicate":
            probes.append(probes[-1])
        elif bad == "stale":
            pause["step"] = 250
        else:
            (work / "fit.json").touch()

    with pytest.raises(ValueError):
        invoke(tamper)
    assert not (results / "rehearsal.json").exists()


def test_forced_failure_is_separate_from_live_measurements(tmp_path):
    pytest.importorskip("torch")
    rehearsal.challenge_guard(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "forced-stop.jsonl").read_text().splitlines()]
    assert [r["severe_streak"] for r in rows] == [1, 2]
    assert not (tmp_path / "health.jsonl").exists()


def test_schedule_is_checked_from_the_restored_snapshot(tmp_path):
    torch = pytest.importorskip("torch")
    import v2_worker_recovery as recovery

    path = tmp_path / "recovery.pt"
    pin = {"n_train": 2972, "panel_sha256": "test"}
    state = {"format": recovery.RECOVERY_FORMAT, "step": 500,
             "identity": {"total_steps": 11888, "panel_sha256": "test"},
             "optimizer": {"param_groups": [{"initial_lr": lr} for lr in (2e-5, 1e-4, 1e-4)]},
             "scheduler": {"last_epoch": 500},
             "resumes": [{"step": 250, "paused": True, "margin_max_abs_diff": 0.0}]}
    torch.save(state, path)
    assert rehearsal.verify_schedule(path, pin)["total_steps"] == 11888
    with pytest.raises(ValueError):
        rehearsal.verify_schedule(path, dict(pin, n_train=3850))
    with pytest.raises(ValueError, match="panel"):
        rehearsal.verify_schedule(path, dict(pin, panel_sha256="other"))
    state["optimizer"]["param_groups"][0]["initial_lr"] = 2e-4
    torch.save(state, path)
    with pytest.raises(ValueError):
        rehearsal.verify_schedule(path, pin)
