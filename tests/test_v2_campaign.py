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
    checks = {"controls": c.sha(Path(c.controls.__file__)), "package": c.sha(data / "manifest.json")}
    for split in ("fold0", "validation"):
        p = cache / f"{split}.npz"
        np.savez(p, ids=["one"], matched_rocket=np.array([[1], [3], [8]]))
        checks[split] = c.sha(p)
    c.write(cache / "checks.json", checks)
    splits = ("fold0", "validation")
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

    def resources(self):
        return 140000, 3000, 150

    def fit(self, split, view, seed, pilot=False, slot=""):
        folder = self.results / "fits" / f"{split}-{view}-{seed}{slot}"
        folder.mkdir(parents=True)
        model = folder / "model.pt"
        model.write_bytes(b"checkpoint")
        meta = dict(model_sha256=c.sha(model), step_seconds=.09, wall=100, train_seconds=9, transfer=20)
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
