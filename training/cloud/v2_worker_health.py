"""Encoder health probes for the v2 worker (v2_worker.py), as in the 19 Dec diagnostic (work/retrain/replay-20261219-1343).

panel   a fixed set of real curves from the fit's own train.jsonl: every fourth row in file order, each channel that is
        not flat, z-scaled by `scale`; when there are more than PANEL_SIZE, PANEL_SIZE of them drawn with
        numpy default_rng(820) without replacement. Fewer are kept as they are (small test folds).
probe   per curve, the encoder's within-curve spread over time relative to its size (tv); per neighbouring pair of
        curves, how far apart their projected soft tokens lie relative to their size (pair). Both in eval mode, on
        sections of 128 curves, exactly as diagnostic.py `health`. Plus the synthetic six-curve encoder_response.
classify
        severe:  pair_median < 0.01 and tv10 (fraction of curves with tv < 0.1) > 0.9
        warning: pair_median < 0.30 or tv10 > 0.10
        healthy: otherwise. Any value that is not finite raises.
Guard   counts consecutive severe readings; two in a row stop the fit.
"""
import datetime
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

PANEL_SIZE = 256
PANEL_SEED = 820
PANEL_STRIDE = 4
SECTION = 128
SEVERE_PAIR = 0.01
SEVERE_TV10 = 0.9
WARN_PAIR = 0.30
WARN_TV10 = 0.10
SEVERE_STREAK = 2
PROBE_EVERY = 250


class HealthError(RuntimeError):
    """The encoder lost its sensitivity to the curves: two consecutive severe probes, or a severe last probe."""


def panel(rows: list[dict], scale, device, dtype=torch.float32, n: int = PANEL_SIZE) -> torch.Tensor:
    """[k, length] real non-flat z-scaled curves of the fold's training rows (k = n, or fewer when fewer exist)."""
    curves = []
    for row in rows[::PANEL_STRIDE]:
        for s in row["series"]:
            _, sd, z = scale(s["values"])
            if sd > 0:
                curves.append(z)
    if not curves:
        raise ValueError("no non-flat training curves for the health panel")
    if len({len(c) for c in curves}) != 1:
        raise ValueError("the health panel curves differ in length")
    if len(curves) > n:
        curves = [curves[i] for i in np.random.default_rng(PANEL_SEED).choice(len(curves), size=n, replace=False)]
    return torch.tensor(curves, dtype=torch.float32).to(device=device, dtype=dtype)


def panel_digest(x: torch.Tensor) -> str:
    t = x.detach().to("cpu", torch.float32).contiguous()
    return hashlib.sha256(f"{tuple(t.shape)}|".encode() + t.numpy().tobytes()).hexdigest()


@torch.no_grad()
def probe(model, x: torch.Tensor, encoder_response) -> dict:
    """diagnostic.py `health` on the panel: tv10, tv01, tv_median, enc, proj, pair_median, pair_low, synthetic."""
    was = model.training
    model.eval()
    try:
        tv, spatial, proj, pair = [], [], [], []
        for section in x.split(SECTION):
            h = model.encoder(section)
            z = model.projector(h)
            tv.append((h - h.mean(1, keepdim=True)).flatten(1).norm(dim=1) / h.flatten(1).norm(dim=1))
            spatial.append((h - h.mean(0, keepdim=True)).norm() / h.norm())
            proj.append((z - z.mean(0, keepdim=True)).norm() / z.norm())
            pair.append((z - z.roll(1, 0)).flatten(1).norm(dim=1) / z.flatten(1).norm(dim=1))
        a, p = torch.cat(tv).float(), torch.cat(pair).float()
        return {"n": len(a), "synthetic": float(encoder_response(model)),
                "tv10": float((a < .10).float().mean()), "tv01": float((a < .01).float().mean()),
                "tv_median": float(a.median()), "enc": float(torch.stack(spatial).float().mean()),
                "proj": float(torch.stack(proj).float().mean()), "pair_median": float(p.median()),
                "pair_low": float((p < .01).float().mean())}
    finally:
        model.train(was)


def classify(stats: dict) -> str:
    bad = [k for k, v in stats.items() if isinstance(v, float) and not math.isfinite(v)]
    if bad:
        raise FloatingPointError(f"health values not finite: {bad}")
    if stats["pair_median"] < SEVERE_PAIR and stats["tv10"] > SEVERE_TV10:
        return "severe"
    if stats["pair_median"] < WARN_PAIR or stats["tv10"] > WARN_TV10:
        return "warning"
    return "healthy"


def probe_due(step: int, steps_per_epoch: int, stop_after: int | None) -> str | None:
    """Why a probe runs after `step` updates (None: no probe). Step 0 is the start."""
    if step == 0:
        return "start"
    if step % steps_per_epoch == 0:
        return "epoch"
    if step == stop_after:
        return "stop_after"
    if step % PROBE_EVERY == 0:
        return "interval"
    return None


def restore_log(path: Path, length: int, step: int):
    """Keep one trace for the resumed trajectory and retain any uncommitted readings separately."""
    with path.open("r+b") as f:
        saved = f.read(length)
        if len(saved) != length or not saved.endswith(b"\n") or json.loads(saved.splitlines()[-1])["step"] != step:
            raise HealthError("health log differs from the saved checkpoint")
        tail = f.read()
        if tail:
            with path.with_name(f"health-rollback-{time.time_ns()}.jsonl").open("xb") as archive:
                archive.write(tail)
                archive.flush()
                os.fsync(archive.fileno())
            f.truncate(length)
            os.fsync(f.fileno())


class Guard:
    """Consecutive severe readings and warning count; `state` round-trips through the recovery checkpoint."""

    def __init__(self, state: dict | None = None):
        state = state or {}
        self.streak = int(state.get("severe_streak", 0))
        self.warnings = int(state.get("warnings", 0))
        self.severe = int(state.get("severe", 0))
        self.probes = int(state.get("probes", 0))
        self.last = state.get("last")

    def state(self) -> dict:
        return {"severe_streak": self.streak, "warnings": self.warnings, "severe": self.severe,
                "probes": self.probes, "last": self.last}

    def record(self, path, step: int, epoch: int, reason: str, stats: dict) -> str:
        """Classify, append one line to health.jsonl, update the streak; HealthError on the second severe in a row."""
        status = classify(stats)
        self.probes += 1
        self.streak = self.streak + 1 if status == "severe" else 0
        self.warnings += status == "warning"
        self.severe += status == "severe"
        self.last = status
        rec = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "step": step, "epoch": epoch,
               "reason": reason, "status": status, "severe_streak": self.streak, **stats}
        with open(Path(path), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if self.streak >= SEVERE_STREAK:
            raise HealthError(f"{self.streak} consecutive severe health probes at step {step}: pair_median "
                              f"{stats['pair_median']:.4g}, tv10 {stats['tv10']:.3f}")
        return status
