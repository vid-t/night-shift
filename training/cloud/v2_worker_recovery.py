"""Recovery checkpoint and diagnostic pause for the v2 worker (v2_worker.py).

WORK/recovery.pt   the latest healthy probe: trainable tensors (encoder, projector, LoRA), optimizer, scheduler,
                   Python/NumPy/torch/CUDA RNG states, step, epoch, the running loss of the epoch, guard state,
                   history, timing and the run's identity (data, seed, view, code, provenance). Written atomically
                   (temporary file, fsync, rename); tensors and plain values only, read with weights_only=True.
WORK/paused.json   written only by `fit --stop-after N`: the step, recovery.pt's SHA-256, the trainable tensor digests
                   and the margins of the first PAUSE_ROWS monitor rows (eval mode). A resume checks all three.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch

RECOVERY = "recovery.pt"
PAUSED = "paused.json"
FAILED = "failed.json"
RECOVERY_FORMAT = "night-shift-v2-recovery"
PAUSED_FORMAT = "night-shift-v2-paused"
PAUSE_ROWS = 8


def rng_state() -> dict:
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    state = {"python": random.getstate(), "numpy": [kind, keys.tolist(), int(pos), int(has_gauss), float(cached)],
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    v, keys, gauss = state["python"]
    random.setstate((v, tuple(keys), gauss))
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: _cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu(v) for v in obj)
    return obj


def save(path, states: dict, optimizer, scheduler, run: dict) -> None:
    """Write recovery.pt atomically. `states` is vm.component_states(model); `run` holds plain values only."""
    path = Path(path)
    ckpt = {"format": RECOVERY_FORMAT, **run, "states": _cpu(states), "optimizer": _cpu(optimizer.state_dict()),
            "scheduler": scheduler.state_dict(), "rng": rng_state()}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(ckpt, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load(path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != RECOVERY_FORMAT:
        raise ValueError(f"{path} is not a {RECOVERY_FORMAT} file")
    return ckpt


def as_weights(ckpt: dict) -> dict:
    """The recovery tensors in the layout vm.load_weights reads."""
    s = ckpt["states"]
    return {"encoder_state": s["encoder"], "projector_state": s["projector"], "lora_state": s["lora"],
            "lora_enabled": True}
