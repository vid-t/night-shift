"""Exercise the actual CUDA worker on the training portion of one fold. No detector scores or final weights."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import v2_data

WORKER = Path(__file__).with_name("v2_worker.py")


def challenge_guard(results):
    """Exercise the worker's actual stop rule in isolation, without corrupting a real training run."""
    from v2_worker_health import Guard, HealthError

    path = results / "forced-stop.jsonl"
    guard = Guard()
    failed = {"pair_median": 0.001, "tv10": 1.0}
    guard.record(path, 250, 1, "injected", failed)
    try:
        guard.record(path, 500, 1, "injected", failed)
    except HealthError:
        return
    raise ValueError("guard failed to stop after two severe readings")


def read_pause(work, step):
    """Fail closed on a partial, stale or promoted attempt."""
    if any((work / name).exists() for name in ("model.pt", "fit.json")):
        raise ValueError("a rehearsal must never produce a finished fit")
    pause = json.loads((work / "paused.json").read_text())
    if (pause["step"] != step or pause["deterministic"] is not True
            or pause["recovery_sha256"] != v2_data.file_sha256(work / "recovery.pt")):
        raise ValueError(f"expected a recoverable pause at {step}")
    return pause


def probes(work):
    rows = [json.loads(line) for line in (work / "health.jsonl").read_text().splitlines()]
    seen = {}
    for row in rows:
        step = row["step"]
        if step in seen:
            raise ValueError(f"duplicate probe at {step}")
        median, weak = row["pair_median"], row["tv10"]
        if not (row["n"] == 256 and row["status"] == "healthy" and math.isfinite(median) and 0 <= weak <= 1):
            raise ValueError(f"unhealthy sensor response at {step}")
        seen[step] = {"pair_median": median, "tv10": weak}
    if list(seen) != [0, 250, 500]:
        raise ValueError("missing a required sensor probe")
    return seen


def compare(a, b):
    """The same training order on the same GPU must reproduce all three trainable components."""
    if a["step"] != b["step"] or a["digests"] != b["digests"] or set(a["digests"]) != {"encoder", "projector", "lora"}:
        raise ValueError("trainable tensor digests differ")
    scores = a["monitor_margins"]
    if scores != b["monitor_margins"] or len(scores) != 8 or not all(math.isfinite(r["margin"]) for r in scores):
        raise ValueError("monitor margins differ or are invalid")


def verify_schedule(path, fold):
    """Read the actual AdamW and scheduler state, including the restored step, before reporting success."""
    from v2_worker_recovery import load

    checkpoint = load(path)
    total = 4 * fold["n_train"]
    if checkpoint["identity"]["panel_sha256"] != fold["panel_sha256"]:
        raise ValueError("health panel differs from the pinned fold sample")
    rates = [g["initial_lr"] for g in checkpoint["optimizer"]["param_groups"]]
    resume, = checkpoint["resumes"]
    if (rates != [2e-5, 1e-4, 1e-4] or checkpoint["scheduler"]["last_epoch"] != 500
            or checkpoint["identity"]["total_steps"] != total or checkpoint["step"] != 500
            or not resume["paused"] or resume["step"] != 250 or resume["margin_max_abs_diff"] != 0):
        raise ValueError("unexpected schedule or restored state")
    return {"peak_rates": rates, "total_steps": total, "resume": resume}


def run(data, results, fold):
    """Run fresh processes so that a resume cannot accidentally reuse the previous in-memory model."""
    start = time.monotonic()
    part = f"fit/{fold}"
    files = v2_data.verify(data, parts=[part])["files"]
    results.mkdir(parents=True, exist_ok=False)
    challenge_guard(results)

    def pause(name, step, resume=False):
        path = results / name
        cmd = [sys.executable, "-u", str(WORKER), "fit", "--device", "cuda", "--data", str(data / part),
               "--work", str(path), "--seed", "0", "--view", "main", "--stop-after", str(step)]
        if resume:
            cmd.append("--resume")
        print(f"{name} to step {step}", flush=True)
        with (results / f"{name}-{step}.log").open("xb") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        return read_pause(path, step)

    first = pause("repeat-a", 25)
    compare(first, pause("repeat-b", 25))
    continuous = pause("continuous", 500)
    expected = probes(results / "continuous")
    pause("restored", 250)
    restored = pause("restored", 500, resume=True)
    compare(continuous, restored)
    if probes(results / "restored") != expected:
        raise ValueError("sensor response changed on resume")
    pin = next(f for f in v2_data.load_pins()["folds"] if f["name"] == fold)
    report = {
        **verify_schedule(results / "restored/recovery.pt", pin),
        "deterministic": True, "panel_sha256": pin["panel_sha256"],
        "kind": "training-only rehearsal", "fold": fold, "seed": 0, "view": "main",
        "data": {k: v for k, v in files.items() if k.startswith(part + "/")},
        "forced_stop": True, "repeat_25": True, "resume_from": 250, "matched_at": 500, "health": expected,
        "digests": continuous["digests"], "monitor_rows": len(continuous["monitor_margins"]),
        "seconds": time.monotonic() - start,
    }
    with (results / "rehearsal.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=[f["name"] for f in v2_data.load_pins()["folds"]], required=True)
    parser.add_argument("--data", type=Path, required=True, help="partial staged tree with only this fit and manifest")
    parser.add_argument("--results", type=Path, required=True, help="new disposable directory")
    args = parser.parse_args()
    run(args.data, args.results, args.fold)
