"""CPU tests of the v2 worker's health probes (training/cloud/v2_worker_health.py). Run as tests/test_v2_worker.py:

    external/OpenTSLM/.venv/bin/python -m pytest tests/test_v2_health.py --noconftest -q
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from tests.test_v2_worker import W, make_rows, tiny_model  # noqa: E402

vh, vm, ds = W.vh, W.vm, W.ds


def reference_panel(rows, n=256):
    """diagnostic.py `probe_curves`, on the CPU."""
    curves = []
    for row in rows[::4]:
        for s in row["series"]:
            _, sd, z = ds.scale(s["values"])
            if sd > 0:
                curves.append(z)
    if n:
        curves = [curves[i] for i in np.random.default_rng(820).choice(len(curves), size=n, replace=False)]
    return torch.tensor(curves, dtype=torch.float32)


def test_panel_is_the_diagnostic_panel():
    rows = make_rows(n_windows=400, length=32, seed=4)
    rows[0]["series"][0]["values"] = [3.0] * 32               # flat: left out
    got = vh.panel(rows, ds.scale, "cpu")
    assert got.shape == (256, 32)
    assert torch.equal(got, reference_panel(rows))
    assert vh.panel_digest(got) == vh.panel_digest(reference_panel(rows))


def test_small_folds_keep_every_curve_in_order():
    rows = make_rows(n_windows=4, length=16, seed=1)
    got = vh.panel(rows, ds.scale, "cpu")
    want = [ds.scale(s["values"])[2] for r in rows[::4] for s in r["series"]]
    assert torch.equal(got, torch.tensor(want, dtype=torch.float32))
    with pytest.raises(ValueError):
        flat = [{**r, "series": [{**s, "values": [1.0] * 16} for s in r["series"]]} for r in rows]
        vh.panel(flat, ds.scale, "cpu")


def test_probe_matches_the_diagnostic_and_sees_a_collapsed_encoder():
    m = tiny_model()
    x = vh.panel(make_rows(n_windows=40, length=64, seed=2), ds.scale, "cpu")
    stats = vh.probe(m, x, vm.encoder_response)
    assert set(stats) == {"n", "synthetic", "tv10", "tv01", "tv_median", "enc", "proj", "pair_median", "pair_low"}
    assert stats["n"] == len(x) and m.training
    with torch.no_grad():
        z = m.projector(m.encoder(x))
        pair = ((z - z.roll(1, 0)).flatten(1).norm(dim=1) / z.flatten(1).norm(dim=1)).median()
    assert stats["pair_median"] == pytest.approx(float(pair), rel=1e-6)
    assert vh.classify(stats) == "healthy"

    class Constant(torch.nn.Module):          # the same output for every curve and every time step
        def forward(self, x):
            return torch.ones(x.shape[0], 16, 128)

    m.encoder = Constant()
    dead = vh.probe(m, x, lambda model: 0.0)
    assert dead["pair_median"] < 0.01 and dead["tv10"] == 1.0
    assert vh.classify(dead) == "severe"


@pytest.mark.parametrize("pair,tv10,want", [(0.5, 0.0, "healthy"), (0.29, 0.0, "warning"), (0.5, 0.11, "warning"),
                                            (0.009, 0.91, "severe"), (0.009, 0.5, "warning"),
                                            (0.5, 0.95, "warning")])
def test_classify(pair, tv10, want):
    assert vh.classify({"pair_median": pair, "tv10": tv10}) == want


def test_classify_refuses_nonfinite():
    with pytest.raises(FloatingPointError):
        vh.classify({"pair_median": float("nan"), "tv10": 0.0})


def test_probe_schedule():
    due = {s: vh.probe_due(s, 400, 25) for s in range(0, 1300)}
    assert {s for s, r in due.items() if r} == {0, 25, 250, 400, 500, 750, 800, 1000, 1200, 1250}
    assert (due[0], due[25], due[400], due[500]) == ("start", "stop_after", "epoch", "interval")
    assert vh.probe_due(25, 400, None) is None


def test_guard_stops_on_two_consecutive_severe_and_logs_every_probe(tmp_path):
    path = tmp_path / "health.jsonl"
    g = vh.Guard()
    ok, severe = {"pair_median": 0.6, "tv10": 0.0}, {"pair_median": 0.001, "tv10": 0.99}
    assert g.record(path, 0, 0, "start", ok) == "healthy"
    assert g.record(path, 250, 1, "interval", severe) == "severe"
    assert g.record(path, 500, 1, "interval", {"pair_median": 0.1, "tv10": 0.0}) == "warning"   # a dip recovers
    assert g.record(path, 750, 1, "interval", severe) == "severe"
    g2 = vh.Guard(g.state())                                       # survives a recovery round trip
    with pytest.raises(vh.HealthError):
        g2.record(path, 1000, 1, "interval", severe)
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert [x["step"] for x in lines] == [0, 250, 500, 750, 1000]
    assert [x["status"] for x in lines] == ["healthy", "severe", "warning", "severe", "severe"]
    assert all({"step", "pair_median", "tv10", "status", "reason", "epoch"} <= set(x) for x in lines)
    assert g2.state()["warnings"] == 1 and g2.state()["severe"] == 3
