"""Exercise the controller dry, including a real detached watcher against a fake local CLI."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/cloud"))
import v2_campaign as c
import v2_watchdog as guard
from v2_schedule import Forecast, HOUR, ceiling


def plan(workers=4):
    return Forecast(workers, .152, .082, 240, .066, 1200)


def test_budget_and_tiers():
    cap = ceiling(5.4, 13.6, 100)
    assert cap == pytest.approx(16 * HOUR)
    assert ceiling(7, 25, 60) == 5 * HOUR
    assert [plan(n).tier(5400, cap) for n in (1, 2, 3, 4, 7)] == [0, 17, 24, 31, 31]
    assert plan().tier(5401, cap) == 0
    assert plan().tier(5400, 8 * HOUR) == 0
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ceiling(bad, 13.6, 100)
        with pytest.raises(ValueError):
            Forecast(4, bad, 1, 1, 1, 1)
    with pytest.raises(ValueError):
        ceiling(5.4, 13.6, 101)


@pytest.fixture
def cli(tmp_path, monkeypatch):
    cmd = tmp_path / "nebius"
    cmd.write_text(f"""#!{sys.executable}
import json, sys
from pathlib import Path
state = Path(__file__).with_name("stop")
assert sys.argv[1:3] == ["compute", "instance"]
assert sys.argv[4:6] == ["--id", "dedicated"]
if sys.argv[3] == "get":
    print(json.dumps({{"metadata":{{"id":"dedicated"}},"status":{{
        "state":"STOPPED" if state.exists() else "RUNNING",
        "network_interfaces":[{{"public_ip_address":{{"address":"192.0.2.1/32"}}}}]}}}}))
else:
    assert sys.argv[3] == "stop" and sys.argv[6:] == ["--async"]
    state.touch(exist_ok=False)
""")
    cmd.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    return tmp_path


def test_mismatched_host_never_stops_vm(cli):
    with pytest.raises(ValueError), guard.protected("dedicated", "192.0.2.2", cli, time.time() + 20):
        pytest.fail("wrong host accepted")
    assert not (cli / "stop").exists()


@pytest.mark.parametrize("cause", ["success", "exception", "deadline"])
def test_external_stop(cli, cause):
    try:
        deadline = time.time() + (1.5 if cause == "deadline" else 60)
        with guard.protected("dedicated", "192.0.2.1", cli, deadline) as child:
            assert child.poll() is None and (cli / "armed").exists()
            if cause == "exception":
                raise RuntimeError("job failed")
            if cause == "deadline":
                assert child.wait(timeout=12) == 0
    except RuntimeError as e:
        assert cause == "exception" and str(e) == "job failed"
    assert (cli / "stop").exists()
    assert json.loads((cli / "stopped.json").read_text())["state"] == "STOPPED"


def test_controller_crash(cli):
    subprocess.run([sys.executable, "-c", """
from pathlib import Path
import os, sys, time
sys.path.insert(0, sys.argv[2])
from v2_watchdog import protected
with protected('dedicated', '192.0.2.1', Path(sys.argv[1]), time.time()+60):
    os._exit(0)
""", str(cli), str(c.CLOUD)], check=True, timeout=10)
    for _ in range(100):
        if (cli / "stopped.json").exists():
            return
        time.sleep(.05)
    pytest.fail("watchdog did not stop on controller death")


def test_cache_seed_averaging_and_tampering(tmp_path):
    data, cache = tmp_path / "data", tmp_path / "cache"
    data.mkdir()
    cache.mkdir()
    (data / "manifest.json").write_text("frozen")
    for split in ("fold0", "validation"):
        p = cache / f"{split}.npz"
        np.savez(p, ids=["one"], matched_rocket=np.array([[1], [3], [8]]))
    splits = ("fold0", "validation")
    c.write(cache / "checks.json", c.controls.checksums(data, cache, splits))
    c.controls.verify(data, cache, splits)
    c.controls.emit(cache, tmp_path, 17, splits)
    for split, expected in zip(splits, [2, 4]):
        assert json.loads((tmp_path / "scores" / split / "matched_rocket.jsonl").read_text())["margin"] == expected
    p.write_bytes(b"changed")
    with pytest.raises(ValueError):
        c.controls.verify(data, cache, splits)


class FakeRemote:
    """No cloud calls. Exercise folder names, file boundaries and release order."""
    def __init__(self, results):
        self.results = results
        self.fits = []
        self.sent = []

    def setup(self, files):
        assert "training/cloud/v2_worker.py" in files

    def put(self, path, name, digest):
        assert name.startswith(("data/fit/", "data/inputs/"))
        if name == "data/inputs/test.jsonl":
            assert (self.results / "decision.json").exists()
            assert (self.results / "thresholds.json").exists()
        self.sent.append(name)

    def discard_pilots(self, width):
        assert width in (1, 2, 4)

    def resources(self):
        return 140000, 3000, 150

    def fit(self, split, view, seed, pilot=False, slot=""):
        folder = self.results / "fits" / f"{split}-{view}-{seed}{slot}"
        folder.mkdir(parents=True)
        model = folder / "model.pt"
        model.write_bytes(b"checkpoint")
        meta = dict(model_sha256=c.sha(model), step_seconds=.09, peak_gb=6, wall=100, train_seconds=9, transfer=20)
        c.write(folder / "fit.json", meta)
        if not pilot:
            self.fits.append((split, view, seed))
        return meta

    def score(self, split, view, seed, slot=""):
        folder = self.results / "scores" / split
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / f"{view}-{seed}{slot}.jsonl"
        p.write_text(json.dumps(dict(example_id="id", margin=.1, greedy="attack", swaps=[])))
        return 20


def rehearsal(tmp_path, monkeypatch):
    data = tmp_path / "staged"
    (data / "inputs").mkdir(parents=True)
    files = {}
    for name in ("pilot", "final", *c.controls.FOLDS, "validation", "test"):
        (data / "inputs" / f"{name}.jsonl").write_text('{"example_id":"id"}')
        for rel in (f"inputs/{name}.jsonl", f"fit/{name}/train.jsonl", f"fit/{name}/validation.jsonl"):
            files[rel] = "digest"
    frozen = dict(manifest=dict(files=files), code=c.payload())
    args = SimpleNamespace(results=tmp_path, workers=4, data=data, cache=tmp_path)
    monkeypatch.setattr(c, "preflight", lambda a: frozen)
    monkeypatch.setattr(c.controls, "emit", lambda *args: None)
    monkeypatch.setattr(c.metrics, "run", lambda stage, data, results, tier:
                        c.write(results / c.metrics.OUTPUT[stage], dict(tier=tier)))
    return c.Campaign(args, FakeRemote(tmp_path), frozen, time.time(), 16 * HOUR)


def test_complete_tier_and_release_order(tmp_path, monkeypatch):
    campaign = rehearsal(tmp_path, monkeypatch)
    campaign.run()
    assert len(campaign.remote.fits) == 31
    assert all(f[0] == "final" for f in campaign.remote.fits[:3])
    for i, arm in enumerate(c.BLOCKS):
        assert {f[1:] for f in campaign.remote.fits[3+i*7:10+i*7]} == {arm}
    assert campaign.remote.sent[-1] == "data/inputs/test.jsonl"
    assert (tmp_path / "downloaded.json").exists()
    assert not (tmp_path / "test.json").exists()  # happens only after STOPPED


def test_no_historical_release_if_core_fails(tmp_path, monkeypatch):
    campaign = rehearsal(tmp_path, monkeypatch)
    original = campaign.remote.fit

    def fail(split, *args):
        if split == "fold1":
            raise ValueError("bad fit")
        return original(split, *args)

    monkeypatch.setattr(campaign.remote, "fit", fail)
    with pytest.raises(ValueError, match="bad fit"):
        campaign.run()
    assert not any("test" in name for name in campaign.remote.sent)
    assert not (tmp_path / "decision.json").exists()


@pytest.mark.parametrize("arm,tier", [(("curve", 0), 17), (("main", 2), 24)])
def test_optional_interruption_retains_the_last_complete_tier(tmp_path, monkeypatch, arm, tier):
    campaign = rehearsal(tmp_path, monkeypatch)
    original = campaign.remote.fit

    def fail_optional(split, view, seed, *args):
        if split == "fold1" and (view, seed) == arm:
            raise subprocess.TimeoutExpired("fit", 10)
        return original(split, view, seed, *args)

    monkeypatch.setattr(campaign.remote, "fit", fail_optional)
    campaign.run()
    assert json.loads((tmp_path / "partial.json").read_text())["retained_tier"] == tier
    assert json.loads((tmp_path / "decision.json").read_text())["tier"] == tier
    assert (tmp_path / "downloaded.json").exists()


def test_pilot_uses_last_safe_width_on_peak_memory(tmp_path, monkeypatch):
    campaign = rehearsal(tmp_path, monkeypatch)
    original = campaign.remote.fit

    def spike(*args):
        fit = original(*args)
        if args[-1].startswith("-4-"):
            fit["peak_gb"] = 40
        return fit

    monkeypatch.setattr(campaign.remote, "fit", spike)
    assert campaign.pilot().workers == 2
    assert json.loads((tmp_path / "pilot-4.json").read_text())["peak_fraction"] > .8


def test_offline_restart_does_not_rescore_or_overwrite(tmp_path, monkeypatch):
    emit = c.controls.emit
    campaign = rehearsal(tmp_path, monkeypatch)
    campaign.run()
    c.write(tmp_path / "budget.json", dict(instance="dedicated", start=campaign.start, hourly=5.4, extras=13.6))
    guard.record_stop("dedicated", tmp_path)
    monkeypatch.setattr(c.controls, "emit", emit)
    calls = []

    def compute(source, data, cache, splits):
        cache.mkdir()
        calls.append("compute")
        if len(calls) == 1:
            raise OSError("interrupted CPU fit")
        np.savez(cache / "test.npz", ids=["id"], matched_hgb=np.ones((3, 1)))
        c.write(cache / "checks.json", c.controls.checksums(data, cache, splits))

    campaign.a.source = tmp_path
    (campaign.data / "manifest.json").write_text("manifest")
    monkeypatch.setattr(c.controls, "_compute", compute)
    with pytest.raises(OSError):
        c.finish(campaign.a)
    assert not (tmp_path / "test-controls").exists()
    run = c.metrics.run
    monkeypatch.setattr(c.metrics, "run", lambda *args: (_ for _ in ()).throw(RuntimeError("report interrupted")))
    with pytest.raises(RuntimeError, match="report interrupted"):
        c.finish(campaign.a)
    assert (tmp_path / "scores/test/matched_hgb.jsonl").exists()
    monkeypatch.setattr(c.metrics, "run", run)
    c.finish(campaign.a)
    assert len(calls) == 2
    with pytest.raises(ValueError, match="already completed"):
        c.finish(campaign.a)
    (tmp_path / "scores/test/main-0.jsonl").write_text("altered")
    with pytest.raises(ValueError, match="predictions changed"):
        c.finish(campaign.a)


def test_shutdown_retries_through_a_long_outage(tmp_path, monkeypatch):
    clock = [0]
    monkeypatch.setattr(guard, "time", SimpleNamespace(
        time=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    monkeypatch.setattr(guard, "instance", lambda _: {"status": {
        "state": "STOPPED" if clock[0] >= 3400 else "STOPPING"}})
    guard.stop("dedicated", tmp_path, 0)
    assert clock[0] == 3400
    assert (tmp_path / "stopped.json").exists()


def test_confirm_stop_is_read_only(cli):
    c.write(cli / "budget.json", dict(instance="dedicated"))
    with pytest.raises(RuntimeError):
        guard.confirm(cli)
    assert not (cli / "stop").exists()
    (cli / "stop").touch()
    guard.confirm(cli)
    assert (cli / "stopped.json").exists()


def test_overrun_during_optional_wave_keeps_the_core(tmp_path, monkeypatch):
    campaign = rehearsal(tmp_path, monkeypatch)
    now = [campaign.start]
    monkeypatch.setattr(c, "time", SimpleNamespace(time=lambda: now[0]))
    score = campaign.remote.score

    def slower(split, view, *args):
        if view == "curve":
            now[0] = campaign.start + 9.5 * HOUR - 2
        return score(split, view, *args)

    monkeypatch.setattr(campaign.remote, "score", slower)
    campaign.run()
    partial = json.loads((tmp_path / "partial.json").read_text())
    assert partial["retained_tier"] == 17
    assert "timing overrun" in partial["error"]
    assert json.loads((tmp_path / "decision.json").read_text())["tier"] == 17


def test_remote_accepts_only_the_requested_gpu_fit_and_verified_files(tmp_path, monkeypatch):
    remote = c.Remote("user@192.0.2.1", tmp_path / "key", tmp_path, time.time() + 60,
                      SimpleNamespace(poll=lambda: None))
    assert "-oStrictHostKeyChecking=yes" in remote.ssh and "-oForwardAgent=no" in remote.ssh
    model = tmp_path / "fake-model"
    model.write_bytes(b"adapter")
    digest = c.sha(model)
    meta = dict(seed=1, view="main", epochs=4, pilot=False, device="cuda", steps=15400,
                data=dict(train_rows=3850), model_sha256=digest)
    files = {"model.pt": model.read_bytes(), "fit.json": json.dumps(meta).encode(),
             "monitor_scores.jsonl": b"monitor", "validation.jsonl": b"predictions", "health.jsonl": b"readings"}
    commands = []

    def execute(command, dest=None, **kwargs):
        if command.startswith("sha256sum "):
            import hashlib
            return hashlib.sha256(files[Path(command).name]).hexdigest().encode()
        if command.startswith("cat "):
            dest.write(files[Path(command).name])
        else:
            commands.append(command)

    monkeypatch.setattr(remote, "call", execute)
    remote.fit("final", "main", 1)
    remote.score("validation", "main", 1)
    assert len(commands) == 2
    assert all("--device cuda" in cmd and "--data data/fit/final" in cmd for cmd in commands)
    assert "--inputs data/inputs/validation.jsonl" in commands[-1]
    assert (tmp_path / "fits/final-main-1/health.jsonl").read_bytes() == b"readings"
    assert (tmp_path / "fits/final-main-1/model.pt").read_bytes() == b"adapter"
    assert (tmp_path / "scores/validation/main-1.jsonl").read_bytes() == b"predictions"
    files["model.pt"] = b"other"
    with pytest.raises(ValueError, match="changed model"):
        remote.score("test", "main", 1)
    assert len(commands) == 2
    files["fit.json"] = json.dumps(dict(meta, seed=2, steps=11550)).encode()
    with pytest.raises(ValueError, match="steps"):
        remote.fit("final", "main", 2)


def test_staged_truth_and_metric_schema_agree(tmp_path):
    path = tmp_path / "truth/fold0.jsonl"
    path.parent.mkdir()
    row = dict(version="20.07", file="test1", example_id="record/window/loop", window_id="record/window",
               loop="loop", label="attack", window_kind="attack", scored=True, primary=True, offset=5, attack_ids="1")
    path.write_text(json.dumps(row))
    assert c.metrics.load_truth(tmp_path, "fold0", {}).primary.tolist() == [True]
    path.write_text(json.dumps(dict(row, primary=False)))
    with pytest.raises(c.metrics.InputError, match="primary"):
        c.metrics.load_truth(tmp_path, "fold0", {})
