"""Run one fixed study on an existing dedicated VM. See V2.md before using the paid command."""
import argparse
import concurrent.futures as futures
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import v2_controls as controls
import v2_data
import v2_metrics as metrics
import v2_watchdog as guard
from v2_remote import CLOUD, ROOT, Remote, payload, sha
from v2_schedule import BLOCKS, HOUR, PILOT_FORWARDS, Forecast, batches, ceiling


def write(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, sort_keys=True, allow_nan=False, indent=2)
        out.write("\n")


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def preflight(a):
    if git("status", "--porcelain"):
        raise RuntimeError("commit or separate local changes before running")
    manifest = v2_data.verify(a.data)
    if sha(a.source / "examples.parquet") != controls.PARQUET:
        raise ValueError("unverified source")
    checks = controls.verify(a.data, a.cache)
    return dict(commit=git("rev-parse", "HEAD"), code=payload(), manifest=manifest,
                controls=checks, metrics=sha(CLOUD / "v2_metrics.py"))


def validate_score(path, source):
    """Check pilot and live worker results before accepting them. Never inspect outcomes here."""
    with source.open() as stream:
        expected = {r["example_id"]: len(r.get("donor_ids", [])) for r in map(json.loads, stream)}
    with path.open() as stream:
        for row in map(json.loads, stream):
            swaps = row["swaps"]
            if (len(swaps) != expected.pop(row["example_id"], -1) or not isinstance(row["greedy"], str)
                    or not all(math.isfinite(v) for v in [row["margin"], *swaps])):
                raise ValueError(f"invalid score in {path}")
    if expected:
        raise ValueError(f"missing scores in {path}")


def parallel(items, task, check=None):
    executor = futures.ThreadPoolExecutor(max_workers=len(items))
    try:
        jobs = [executor.submit(task, item) for item in items]
        # Drain the complete wave before falling back from an optional arm. Otherwise
        # a still-running worker could compete with the final scoring processes.
        if check:
            while futures.wait(jobs, timeout=3).not_done:
                check()
        else:
            futures.wait(jobs)
        return [job.result() for job in jobs]
    finally:
        # Free the main thread to trigger the watchdog even when another SSH session is hung.
        executor.shutdown(wait=False, cancel_futures=True)


class Campaign:
    def __init__(self, a, remote, frozen, start, paid):
        self.a, self.remote, self.frozen = a, remote, frozen
        self.results, self.data = a.results, a.data
        self.start, self.paid, self.deadline = start, paid, start + paid - HOUR
        self.sent = set()

    def stage(self, split, scoring=False):
        names = ([f"inputs/{split}.jsonl"] if scoring else
                 [f"fit/{split}/{name}.jsonl" for name in ("train", "validation")])
        for name in names:
            if name not in self.sent:
                digest = self.frozen["manifest"]["files"][name]
                self.remote.put(self.data / name, "data/" + name, digest)
                self.sent.add(name)

    def scores(self, split, view, seed, slot=""):
        elapsed = self.remote.score(split, view, seed, slot)
        path = self.results / "scores" / split / f"{view}-{seed}{slot}.jsonl"
        validate_score(path, self.data / "inputs" / f"{split}.jsonl")
        write(path.with_suffix(".timing.json"), {"wall_seconds": elapsed})
        return elapsed

    def pilot(self):
        self.stage("pilot")
        plan = None
        for count in sorted({1, self.a.workers, min(self.a.workers, 2), min(self.a.workers, 4)}):
            slots = [f"-{count}-{i}" for i in range(count)]
            peak = 0

            def sample():
                nonlocal peak
                total, used, free = self.remote.resources()
                peak = max(peak, used / total)
                if free < 50 or time.time() - self.start > 1.5 * HOUR:
                    raise RuntimeError("pilot exceeded disk or setup limit")
                return total

            total_mib = sample()
            fits = parallel(slots, lambda s: self.remote.fit("pilot", "main", 0, True, s), sample)
            peak = max(peak, sum(f["peak_gb"] for f in fits) * 1024 / total_mib)
            seconds = []
            if peak <= 0.8:
                self.stage("pilot", scoring=True)
                seconds = parallel(slots, lambda s: self.scores("pilot", "main", 0, s), sample)
                sample()
            report = dict(workers=count, step=max(f["step_seconds"] for f in fits),
                          peak_fraction=peak, fits=fits, scoring=seconds)
            write(self.results / f"pilot-{count}.json", report)
            self.remote.discard_pilots(count)
            for slot in slots:
                path = self.results / "fits" / f"pilot-main-0{slot}" / "model.pt"
                path.unlink(missing_ok=True)
            if peak > 0.8:
                if plan is None:
                    raise RuntimeError("no pilot width has sufficient GPU headroom")
                break
            # Include loading and network time in the observed score rate. Count a real and
            # three donor forwards, with no pilot accuracy or historical input.
            step = report["step"]
            rate = max(seconds) / PILOT_FORWARDS
            loading = max(240, max(f["wall"] - f["train_seconds"] for f in fits))
            transfer = max(1200, 3 * max(f["transfer"] for f in fits) + 600)
            plan = Forecast(workers=count, step=step, score=rate, overhead=loading,
                            monitor=max(rate, step), transfer=transfer)
            next_count = min(count * 2, self.a.workers)
            if peak * next_count / count > 0.8 and count < self.a.workers:
                # Do not attempt a wider wave when memory use projects above the safe limit.
                break
        return plan

    def require_time(self, remaining):
        if time.time() + remaining > self.deadline:
            raise RuntimeError("insufficient protected time. Study incomplete")

    def train(self, plan, tier):
        self.stage("final")
        final_batches = batches([0, 1, 2], plan.workers)
        for i, wave in enumerate(final_batches):
            self.require_time(plan.evaluation + plan.finals * (1 - i / len(final_batches)) + 2 * plan.block)
            parallel(wave, lambda seed: self.remote.fit("final", "main", seed))
        # Reserve evaluation and the shutdown hour even if speed changes after the pilot.
        fold_deadline = min(time.time() + 9.5 * HOUR, self.deadline - plan.evaluation - 60)
        block = plan.block
        completed = 0
        for view, seed in BLOCKS[:(tier - 3) // 7]:
            started = time.time()
            if started + block * max(1, 2 - completed) > fold_deadline:
                break
            try:
                self.fold_block(view, seed, plan, fold_deadline)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                if completed < 2:
                    raise
                write(self.results / "partial.json", dict(view=view, seed=seed, error=str(error),
                                                          retained_tier=3 + 7 * completed))
                break
            block = max(block, 1.25 * (time.time() - started))
            completed += 1
            write(self.results / f"block-{completed}.json", dict(at=time.time(), view=view, seed=seed))
        if completed < 2:
            raise RuntimeError("core study incomplete")
        return 3 + 7 * completed

    def fold_block(self, view, seed, plan, fold_deadline):
        self.remote.deadline = fold_deadline
        try:
            for i, wave in enumerate(plan.waves):
                remaining = sum(plan.fold(w[0]) for w in plan.waves[i:]) * 1.25
                if time.time() + remaining > fold_deadline:
                    raise RuntimeError("fold timing overrun. Incomplete block")
                for j in wave:
                    self.stage(f"fold{j}")
                parallel(wave, lambda j: self.remote.fit(f"fold{j}", view, seed))
                for j in wave:
                    self.stage(f"fold{j}", scoring=True)
                parallel(wave, lambda j: self.scores(f"fold{j}", view, seed))
                if time.time() > fold_deadline:
                    raise RuntimeError("fold timing overrun after scoring")
        finally:
            self.remote.deadline = self.deadline

    def evaluate(self, tier, plan):
        self.require_time(plan.evaluation)
        if preflight(self.a) != self.frozen:
            raise ValueError("code, controls or staged data changed during training")
        controls.emit(self.a.cache, self.results, tier)
        metrics.run("folds", self.data, self.results, tier)
        self.stage("validation", scoring=True)
        for wave in batches([0, 1, 2], plan.workers):
            parallel(wave, lambda seed: self.scores("validation", "main", seed))
        metrics.run("calibrate", self.data, self.results, tier)
        lock = {str(p.relative_to(self.results)): sha(p) for p in self.results.glob("fits/*/fit.json")}
        for seed in range(3):
            model = self.results / f"fits/final-main-{seed}/model.pt"
            if sha(model) != json.loads(model.with_name("fit.json").read_text())["model_sha256"]:
                raise ValueError("final artifact changed")
        for name in ("freeze.json", "folds.json", "thresholds.json"):
            lock[name] = sha(self.results / name)
        write(self.results / "decision.json", dict(at=time.time(), tier=tier, sha256=lock))
        self.require_time(plan.evaluation / 2)
        self.stage("test", scoring=True)
        for wave in batches([0, 1, 2], plan.workers):
            parallel(wave, lambda seed: self.scores("test", "main", seed))
        write(self.results / "downloaded.json", dict(at=time.time(), tier=tier,
                                                     scores=historical_hashes(self.results)))

    def run(self):
        write(self.results / "freeze.json", self.frozen)
        self.remote.deadline = min(self.deadline, self.start + 1.5 * HOUR)
        self.remote.setup(self.frozen["code"])
        plan = self.pilot()
        self.remote.deadline = self.deadline
        elapsed = time.time() - self.start
        tier = plan.tier(elapsed, self.paid)
        write(self.results / "schedule.json", dict(setup=elapsed, plan=asdict(plan), tier=tier,
                                                   block=plan.block, finals=plan.finals, scoring=plan.evaluation))
        print(f"Pilot complete. Planned {tier} fits at {plan.workers} concurrent workers.", flush=True)
        if not tier:
            raise RuntimeError("no complete tier fits the budget")
        tier = self.train(plan, tier)
        self.evaluate(tier, plan)


def historical_hashes(folder):
    return {arm: sha(folder / "scores/test" / f"{arm}.jsonl") for arm in metrics.FINAL_ARMS}


def finish(a):
    """Offline only. Never run or re-run neural inference from here."""
    folder = a.results
    stopped = json.loads((folder / "stopped.json").read_text())
    budget = json.loads((folder / "budget.json").read_text())
    if stopped["state"] != "STOPPED" or stopped["instance"] != budget["instance"]:
        raise ValueError("stop not confirmed")
    if not (folder / "cost.json").exists():
        record_cost(folder, budget["start"], budget["hourly"], budget["extras"])
    if preflight(a) != json.loads((folder / "freeze.json").read_text()):
        raise ValueError("offline inputs differ from the frozen experiment")
    decision = json.loads((folder / "decision.json").read_text())
    downloaded = json.loads((folder / "downloaded.json").read_text())
    if downloaded["scores"] != historical_hashes(folder):
        raise ValueError("downloaded predictions changed")
    tier = downloaded["tier"]
    if decision["tier"] != tier or any(sha(folder / p) != h for p, h in decision["sha256"].items()):
        raise ValueError("decision or tier changed")
    if (folder / "test.json").exists():
        raise ValueError("historical evaluation already completed")
    cache = folder / "test-controls"
    if not cache.exists():
        controls.prepare(a.source, a.data, cache, ("test",))
    controls.verify(a.data, cache, ("test",))
    controls.emit(cache, folder, tier, ("test",))
    metrics.run("test", a.data, folder, tier)


def record_cost(folder, start, hourly, extras):
    hours = (json.loads((folder / "stopped.json").read_text())["at"] - start) / HOUR
    write(folder / "cost.json", dict(hours=hours, estimated_compute=hours * hourly,
                                     reserve=extras, invoice_verified=False))


def paid_run(a):
    match = re.fullmatch(r"[a-z_][a-z0-9_-]*@([0-9.]+)", a.host)
    if not match or not re.fullmatch(r"[a-zA-Z0-9-]+", a.instance_id) or not a.key.is_file():
        raise ValueError("require a valid instance ID, user@IPv4 and a local key file")
    if a.started_at.tzinfo is None or a.started_at.timestamp() > time.time():
        raise ValueError("use actual VM start time with timezone")
    start, paid = a.started_at.timestamp(), ceiling(a.hourly, a.extras, a.budget)
    deadline = start + paid - HOUR
    a.results.mkdir(exist_ok=False, parents=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("termination requested"))
    try:
        with guard.protected(a.instance_id, match[1], a.results, deadline) as watcher:
            write(a.results / "budget.json", dict(start=start, stop_by=deadline, hourly=a.hourly,
                                                  extras=a.extras, budget=a.budget, instance=a.instance_id))
            if time.time() > start + 1.5 * HOUR:
                raise RuntimeError("setup window already spent")
            frozen = preflight(a)
            remote = Remote(a.host, a.key, a.results, deadline, watcher)
            Campaign(a, remote, frozen, start, paid).run()
    finally:
        stopped = a.results / "stopped.json"
        if stopped.exists():
            record_cost(a.results, start, a.hourly, a.extras)
        else:
            print("STOP NOT VERIFIED. Check the VM in Nebius immediately.", file=sys.stderr)
    finish(a)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("confirm-stop").add_argument("--results", type=Path, required=True)
    commands = {name: sub.add_parser(name) for name in ("check", "finish", "run")}
    for mode, cmd in commands.items():
        for arg in ("source", "data", "cache", *(("results",) if mode != "check" else ())):
            cmd.add_argument("--" + arg, type=Path, required=True)
    cmd = commands["run"]
    cmd.add_argument("--host", required=True)
    cmd.add_argument("--key", type=Path, required=True)
    cmd.add_argument("--instance-id", required=True)
    cmd.add_argument("--started-at", type=datetime.fromisoformat, required=True)
    cmd.add_argument("--workers", type=int, choices=range(1, 8), default=4)
    for arg in ("budget", "hourly", "extras"):
        cmd.add_argument("--" + arg, type=float, required=True)
    cmd.add_argument("--approve-training-and-stop", action="store_true", required=True)
    a = parser.parse_args(argv)
    os.umask(0o077)
    if a.action == "confirm-stop":
        guard.confirm(a.results)
    elif a.action == "check":
        print("Verified corrected v2 package and controls for commit", preflight(a)["commit"])
    elif a.action == "finish":
        finish(a)
    else:
        paid_run(a)


if __name__ == "__main__":
    main()
