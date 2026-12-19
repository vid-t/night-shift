"""Night Shift v2 worker: fit one OpenTSLM-SP 1B detector on the corrected data, or score inputs with a finished fit.

Run from the repo root in OpenTSLM's environment:

    external/OpenTSLM/.venv/bin/python training/cloud/v2_worker.py fit \
        --data DIR --work DIR --seed 0 --view main [--pilot]
    external/OpenTSLM/.venv/bin/python training/cloud/v2_worker.py score \
        --data DIR --work DIR --inputs FILE --output FILE

fit     DIR holds train.jsonl (the fit rows) and validation.jsonl (train-split monitor rows: the monitor loss after
        each epoch and the internal test after the fit). WORK must not exist; the worker creates it.
        Starts from the pinned 1B sleep checkpoint (encoder, projector and LoRA, all checked), a fresh AdamW
        (encoder 2e-4, projector and LoRA 1e-4, weight decay 1e-2), batch 1, gradient clip 1.0, 3% linear warmup and
        linear decay over exactly four epochs. Every epoch is saved; epoch four is WORK/model.pt and the only one
        that counts. The answer is `attack` or `normal` from the structured label. Stops on a loss, gradient,
        encoder response or margin that is not finite, a dead encoder (response under 0.01 at the start, after each
        epoch and after reload), wrong weights or wrong answer tokens. After training it reloads model.pt into a
        fresh model and checks it gives the same tensors and margins.
        --pilot: a disposable one-epoch rehearsal on 48 training rows (both labels, the longest prompts among them)
        and 16 monitor rows, for plumbing, memory and speed. Its weights are not for any comparison.
        Writes WORK/model.pt, WORK/fit.json, WORK/epochs/epoch_<k>.pt, WORK/monitor_scores.jsonl.
        fit.json holds model_sha256, seed, view, epochs, pilot, step_seconds (wall seconds per training step),
        peak_gb (peak GPU memory in GiB, 0.0 on CPU) and the provenance of every input.

score   DIR is the data of the fit (its train.jsonl rebuilds the training-only normalizers; its SHA-256 must match).
        WORK is a finished fit: model.pt must match fit.json. INPUTS is JSONL with only example_id, version, loop,
        loop_name, series and, optionally, donor_ids: three example_ids of rows in the same file whose normalized
        curves replace the recipient's while its text stays as it is (same loop and channel layout required).
        OUTPUT gets one line per input, in input order:
            {"example_id": ..., "margin": float, "greedy": str, "swaps": [three floats] or []}
        margin is logit(attack) - logit(normal) at the forced begin-of-text token that starts the answer, in float32;
        it is not a probability. greedy is the single most likely next token there, over the whole vocabulary.

Views: main (zsize curves, size and law hints) and curve (the same curves, no derived numbers). See
training/HAIAttackQADataset.py, `render_v2`.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAINING = ROOT / "training"
OPENTSLM_SRC = ROOT / "external" / "OpenTSLM" / "src"
for _p in (str(HERE), str(OPENTSLM_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import v2_model as vm  # noqa: E402


def _dataset_module():
    spec = importlib.util.spec_from_file_location("night_shift_hai_dataset", TRAINING / "HAIAttackQADataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ds = _dataset_module()

EPOCHS = 4
PILOT_EPOCHS = 1
PILOT_TRAIN = (16, 32)     # attack, normal rows of the pilot
PILOT_MONITOR = (4, 12)
LR_ENCODER = 2e-4
LR_PROJECTOR = 1e-4
LR_LORA = 1e-4
WEIGHT_DECAY = 1e-2
WARMUP_FRAC = 0.03
GRAD_CLIP = 1.0
RELOAD_CHECK_ROWS = 8
RELOAD_ATOL = 1e-2
SCORE_KEYS = set(ds.V2_INPUT_KEYS) | {"donor_ids"}
DONORS = 3
FIT_FORMAT = "night-shift-v2-fit"


class WorkerError(RuntimeError):
    """The inputs or the run are not what the worker accepts: nothing valid was produced."""


class NonFiniteError(WorkerError):
    """A loss, gradient or margin that is not finite."""


def log(*parts) -> None:
    print("[v2_worker]", *parts, flush=True)


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise WorkerError(f"missing {path}")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ids_sha256(rows: list[dict]) -> str:
    return hashlib.sha256("".join(r["example_id"] + "\n" for r in rows).encode()).hexdigest()


def check_fit_rows(rows: list[dict], name: str) -> None:
    """Fit rows: unique IDs, a valid structured label and valid model inputs on every row."""
    if not rows:
        raise WorkerError(f"{name} is empty")
    ids = [r.get("example_id") for r in rows]
    if len(set(ids)) != len(ids):
        raise WorkerError(f"{name} repeats example_ids")
    for r in rows:
        try:
            ds.structured_label(r)
            ds.v2_model_input(r)
        except ValueError as e:
            raise WorkerError(f"{name}: {e}") from e


def pilot_subset(rows: list[dict], seed: int, n_attack: int, n_normal: int) -> list[dict]:
    """Up to n_attack attack and n_normal normal rows, half of each from the longest channel layout, in file order."""
    rng = np.random.default_rng([seed, 20261219])
    longest = max(len(r["series"]) for r in rows)
    pick = []
    for label, n in (("attack", n_attack), ("normal", n_normal)):
        idx = [i for i, r in enumerate(rows) if r["label"] == label]
        long_ = [int(i) for i in rng.permutation([i for i in idx if len(rows[i]["series"]) == longest])]
        first = long_[: n // 2]
        rest = [int(i) for i in rng.permutation([i for i in idx if i not in set(first)])]
        pick += first + rest[: n - len(first)]
    return [rows[i] for i in sorted(pick)]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | None) -> str:
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise WorkerError("--device cuda, but no GPU is visible")
    return device


def train_sample(row: dict, view: str, norms, eos: str) -> dict:
    """The rendered prompt plus the answer the model learns: the structured label and end-of-text."""
    sample = ds.render_v2(row, view, norms)
    sample["answer"] = ds.structured_label(row) + eos
    return sample


def make_optimizer(model):
    """AdamW in three groups (encoder, projector, LoRA) covering exactly the trainable weights, as OpenTSLM's stage."""
    groups = [list(model.encoder.parameters()), list(model.projector.projector.parameters()),
              list(vm.lora_parameters(model).values())]
    covered = {id(p) for g in groups for p in g}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if covered != trainable or sum(len(g) for g in groups) != len(covered):
        raise vm.WeightError("the optimizer groups do not cover exactly the trainable weights")
    return torch.optim.AdamW([
        {"params": groups[0], "lr": LR_ENCODER, "weight_decay": WEIGHT_DECAY},
        {"params": groups[1], "lr": LR_PROJECTOR, "weight_decay": WEIGHT_DECAY},
        {"params": groups[2], "lr": LR_LORA, "weight_decay": WEIGHT_DECAY},
    ])


def _finite(x: float) -> bool:
    return math.isfinite(float(x))


def monitor_loss(model, samples: list[dict]) -> float:
    was = model.training
    model.eval()
    total = 0.0
    try:
        with torch.no_grad():
            for s in samples:
                loss = float(model.compute_loss(vm.collate([s])))
                if not _finite(loss):
                    raise NonFiniteError(f"monitor loss {loss!r}")
                total += loss
    finally:
        model.train(was)
    return total / len(samples)


def checked_margins(model, samples, batch_size, what) -> list[tuple[float, str]]:
    out = vm.margins(model, samples, batch_size)
    bad = sum(not _finite(m) for m, _ in out)
    if bad:
        raise NonFiniteError(f"{bad} margins of {what} are not finite")
    return out


def load_fitted(backend, path, expect: dict, digests: dict | None):
    """A fresh model with the fitted weights of `path`; WorkerError if its metadata or tensors differ from the fit."""
    ckpt = vm.read_checkpoint(path)
    wrong = {k: (ckpt.get(k), v) for k, v in expect.items() if ckpt.get(k) != v}
    if wrong:
        raise vm.WeightError(f"{path}: metadata differs from the fit (found, expected): {wrong}")
    model = backend.base_model()
    vm.load_weights(model, ckpt, backend.expected_counts)
    vm.check_trainable(model)
    if digests is not None:
        got = vm.component_digests(model)
        if got != digests:
            raise vm.WeightError(f"{path}: reloaded tensors differ from the fit: {got} != {digests}")
    model.eval()
    return model


def code_hashes() -> dict:
    files = [HERE / "v2_worker.py", HERE / "v2_model.py", TRAINING / "HAIAttackQADataset.py", TRAINING / "launch.py"]
    return {f.name: vm.sha256_file(f) for f in files}


def versions() -> dict:
    import transformers

    try:
        import peft
        peft_version = peft.__version__
    except ImportError:  # pragma: no cover
        peft_version = None
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft_version, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def write_json(path, obj) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def write_jsonl(path, records) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------------------- fit

def fit(data, work, seed: int, view: str, pilot: bool = False, device: str | None = None, backend=None,
        batch_size: int = 8) -> dict:
    """Train one detector into WORK; return the contents of WORK/fit.json."""
    t_start = time.time()
    data, work = Path(data), Path(work)
    if view not in ds.V2_VIEWS:
        raise WorkerError(f"--view must be one of {ds.V2_VIEWS}, got {view!r}")
    if seed < 0:
        raise WorkerError("--seed must be at least 0")
    if work.exists():
        raise WorkerError(f"{work} exists: give a fresh path for every fit")
    train_path, monitor_path = data / "train.jsonl", data / "validation.jsonl"
    train_all, monitor_all = read_jsonl(train_path), read_jsonl(monitor_path)
    check_fit_rows(train_all, "train.jsonl")
    check_fit_rows(monitor_all, "validation.jsonl")
    if {r["label"] for r in train_all} != set(ds.LABELS):
        raise WorkerError("train.jsonl must hold both labels")
    overlap = len({r["example_id"] for r in train_all} & {r["example_id"] for r in monitor_all})
    work.mkdir(parents=True)
    (work / "epochs").mkdir()
    device = resolve_device(device)

    norms = ds.fit_v2_normalizers(train_all)
    norms_sha = ds.normalizer_digest(norms)
    train_rows = pilot_subset(train_all, seed, *PILOT_TRAIN) if pilot else train_all
    monitor_rows = pilot_subset(monitor_all, seed, *PILOT_MONITOR) if pilot else monitor_all
    epochs = PILOT_EPOCHS if pilot else EPOCHS
    log(f"fit view={view} seed={seed} pilot={pilot} epochs={epochs} device={device}: "
        f"{len(train_rows)} training rows, {len(monitor_rows)} monitor rows")

    backend = backend or vm.PinnedBackend(device)
    provenance = backend.provenance()
    seed_everything(seed)
    model = backend.base_model()
    tokens = vm.verify_answer_tokens(model.tokenizer)
    eos = model.tokenizer.eos_token
    train_samples = [train_sample(r, view, norms, eos) for r in train_rows]
    monitor_samples = [train_sample(r, view, norms, eos) for r in monitor_rows]
    start_counts = vm.load_weights(model, backend.start_checkpoint(), backend.expected_counts)
    trainable = vm.check_trainable(model)
    start_digests = vm.component_digests(model)
    start_response = vm.check_encoder(model, "at the start")
    log(f"start weights loaded {start_counts}; encoder response {start_response:.4f}")

    optimizer = make_optimizer(model)
    from transformers import get_linear_schedule_with_warmup

    steps_per_epoch = len(train_samples)
    total = epochs * steps_per_epoch
    warmup = int(WARMUP_FRAC * total)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    step, train_seconds, history = 0, 0.0, []
    meta_common = {"seed": seed, "view": view, "pilot": bool(pilot), "epochs": epochs, "total_steps": total}
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng([seed, epoch]).permutation(steps_per_epoch)
        running = 0.0
        for i in order:
            t = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(vm.collate([train_samples[int(i)]]))
            if not torch.isfinite(loss.detach()).all():
                raise NonFiniteError(f"loss {float(loss.detach())!r} at step {step + 1} ({train_rows[int(i)]['example_id']})")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            if not torch.isfinite(norm).all():
                raise NonFiniteError(f"gradient norm {float(norm)!r} at step {step + 1}")
            optimizer.step()
            scheduler.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            train_seconds += time.perf_counter() - t
            step += 1
            running += float(loss.detach())
        m_loss = monitor_loss(model, monitor_samples)
        response = vm.check_encoder(model, f"after epoch {epoch}")
        path = work / "model.pt" if epoch == epochs else work / "epochs" / f"epoch_{epoch}.pt"
        sha = vm.save_checkpoint(model, path, {**meta_common, "epoch": epoch, "step": step})
        history.append({"epoch": epoch, "step": step, "train_loss": running / steps_per_epoch,
                        "monitor_loss": m_loss, "encoder_response": response,
                        "checkpoint": str(path.relative_to(work)), "sha256": sha,
                        "lr_end": [g["lr"] for g in optimizer.param_groups]})
        log(f"epoch {epoch}/{epochs}: train loss {running / steps_per_epoch:.4f}, monitor loss {m_loss:.4f}, "
            f"encoder response {response:.4f}, saved {path.name}")
    if step != total or scheduler.last_epoch != total:
        raise WorkerError(f"schedule incomplete: {step} steps, scheduler at {scheduler.last_epoch}, planned {total}")
    final_digests = vm.component_digests(model)
    before = checked_margins(model, monitor_samples[:RELOAD_CHECK_ROWS], batch_size, "the trained model")
    peak = vm.peak_gb()
    model_sha = history[-1]["sha256"]
    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    expect = {**meta_common, "epoch": epochs, "step": total}
    model = load_fitted(backend, work / "model.pt", expect, final_digests)
    if vm.sha256_file(work / "model.pt") != model_sha:
        raise vm.WeightError("model.pt changed after it was written")
    reload_response = vm.check_encoder(model, "after reload")
    scored = checked_margins(model, monitor_samples, batch_size, "the monitor rows")
    diff = max(abs(a[0] - b[0]) for a, b in zip(before, scored))
    if diff > RELOAD_ATOL:
        raise vm.WeightError(f"reloaded margins differ by {diff:.3g} (allowed {RELOAD_ATOL})")
    write_jsonl(work / "monitor_scores.jsonl",
                [{"example_id": r["example_id"], "label": r["label"], "margin": m, "greedy": g}
                 for r, (m, g) in zip(monitor_rows, scored)])

    result = {
        "format": FIT_FORMAT,
        "model_sha256": model_sha, "seed": seed, "view": view, "epochs": epochs, "pilot": bool(pilot),
        "step_seconds": train_seconds / total, "peak_gb": peak,
        "steps": total, "steps_per_epoch": steps_per_epoch, "warmup_steps": warmup, "batch_size": 1,
        "optimizer": {"name": "AdamW", "lr_encoder": LR_ENCODER, "lr_projector": LR_PROJECTOR, "lr_lora": LR_LORA,
                      "weight_decay": WEIGHT_DECAY, "warmup_frac": WARMUP_FRAC, "schedule": "linear",
                      "grad_clip": GRAD_CLIP},
        "data": {"train_sha256": vm.sha256_file(train_path), "validation_sha256": vm.sha256_file(monitor_path),
                 "train_ids_sha256": ids_sha256(train_all), "trained_ids_sha256": ids_sha256(train_rows),
                 "train_rows_total": len(train_all), "train_rows": len(train_rows),
                 "train_attack_rows": sum(r["label"] == "attack" for r in train_rows),
                 "monitor_rows_total": len(monitor_all), "monitor_rows": len(monitor_rows),
                 "monitor_ids_in_train": overlap},
        "normalizers_sha256": norms_sha,
        "provenance": provenance, "tokens": tokens,
        "start": {"counts": start_counts, "trainable": trainable, "digests": start_digests,
                  "encoder_response": start_response},
        "final": {"digests": final_digests, "encoder_response_reloaded": reload_response,
                  "reload_max_abs_diff": diff, "reload_rows": len(before)},
        "history": history, "code": code_hashes(), "versions": versions(), "device": device,
        "train_seconds": train_seconds, "seconds": time.time() - t_start,
    }
    write_json(work / "fit.json", result)
    log(f"done: model.pt {model_sha[:12]}, {result['step_seconds']:.3f} s/step, peak {peak:.2f} GiB")
    return result


# ----------------------------------------------------------------------------------------------------------- score

def read_inputs(path) -> list[dict]:
    """Score inputs: only SCORE_KEYS, unique IDs, valid model inputs, donor_ids naming three other rows of the file."""
    rows = read_jsonl(path)
    if not rows:
        raise WorkerError(f"{path} is empty")
    seen = set()
    for r in rows:
        extra = set(r) - SCORE_KEYS
        if extra:
            raise WorkerError(f"input {r.get('example_id')!r} carries fields a scoring input must not have: {sorted(extra)}")
        try:
            ds.v2_model_input(r)
        except ValueError as e:
            raise WorkerError(str(e)) from e
        if r["example_id"] in seen:
            raise WorkerError(f"input {r['example_id']!r} appears twice")
        seen.add(r["example_id"])
    for r in rows:
        donors = r.get("donor_ids")
        if donors is None:
            continue
        if not isinstance(donors, list) or len(donors) != DONORS or not all(isinstance(d, str) for d in donors):
            raise WorkerError(f"input {r['example_id']!r}: donor_ids must be a list of {DONORS} example_ids")
        missing = [d for d in donors if d not in seen]
        if missing:
            raise WorkerError(f"input {r['example_id']!r}: donors not in the inputs: {missing}")
    return rows


def swap_sample(recipient: dict, donor: dict) -> dict:
    """The recipient's rendered prompt (text untouched) with the donor's normalized curves."""
    if len(donor["time_series"]) != len(recipient["time_series"]):
        raise WorkerError("donor and recipient have different numbers of series")
    for a, b in zip(recipient["time_series"], donor["time_series"]):
        if a.shape != b.shape:
            raise WorkerError(f"donor curve shape {b.shape} differs from the recipient's {a.shape}")
    return {**recipient, "time_series_text": list(recipient["time_series_text"]),
            "time_series": [np.array(t, copy=True) for t in donor["time_series"]]}


def score(data, work, inputs, output, device: str | None = None, backend=None, batch_size: int = 8) -> dict:
    """Score INPUTS with the fit in WORK; write OUTPUT; return a summary."""
    data, work = Path(data), Path(work)
    fit_path, model_path = work / "fit.json", work / "model.pt"
    if not fit_path.is_file() or not model_path.is_file():
        raise WorkerError(f"{work} is not a finished fit: it needs fit.json and model.pt")
    fitj = json.loads(fit_path.read_text())
    if fitj.get("format") != FIT_FORMAT:
        raise WorkerError(f"{fit_path} is not a {FIT_FORMAT} file")
    if vm.sha256_file(model_path) != fitj["model_sha256"]:
        raise vm.WeightError(f"{model_path} does not match model_sha256 in fit.json")
    train_path = data / "train.jsonl"
    if vm.sha256_file(train_path) != fitj["data"]["train_sha256"]:
        raise WorkerError(f"{train_path} is not the training file of this fit")
    norms = ds.fit_v2_normalizers(read_jsonl(train_path))
    if ds.normalizer_digest(norms) != fitj["normalizers_sha256"]:
        raise WorkerError("the training-only normalizers differ from the fit's")
    rows = read_inputs(inputs)
    view = fitj["view"]

    device = resolve_device(device)
    backend = backend or vm.PinnedBackend(device)
    if backend.provenance() != fitj["provenance"]:
        raise vm.WeightError("the base weights differ from the ones the fit used")
    expect = {"seed": fitj["seed"], "view": view, "pilot": fitj["pilot"], "epochs": fitj["epochs"],
              "total_steps": fitj["steps"], "epoch": fitj["epochs"], "step": fitj["steps"]}
    model = load_fitted(backend, model_path, expect, fitj["final"]["digests"])
    tokens = vm.verify_answer_tokens(model.tokenizer)
    if tokens != fitj["tokens"]:
        raise vm.WeightError(f"answer tokens {tokens} differ from the fit's {fitj['tokens']}")
    response = vm.check_encoder(model, "of the scoring model")

    by_id = {r["example_id"]: r for r in rows}
    rendered = {r["example_id"]: ds.render_v2(r, view, norms) for r in rows}
    jobs, unchanged = [], 0
    for r in rows:
        rid = r["example_id"]
        jobs.append(rendered[rid])
        for d in r.get("donor_ids") or []:
            if ds.v2_layout(by_id[d]) != ds.v2_layout(r):
                raise WorkerError(f"donor {d!r} of {rid!r} has another loop or channel layout")
            swapped = swap_sample(rendered[rid], rendered[d])
            if swapped["time_series_text"] != rendered[rid]["time_series_text"] or \
                    swapped["pre_prompt"] != rendered[rid]["pre_prompt"]:
                raise WorkerError(f"swap changed the text of {rid!r}")  # pragma: no cover
            unchanged += all(np.array_equal(a, b) for a, b in zip(rendered[rid]["time_series"], swapped["time_series"]))
            jobs.append(swapped)
    results = checked_margins(model, jobs, batch_size, "the inputs")

    records, k = [], 0
    for r in rows:
        margin, greedy = results[k]
        k += 1
        n = len(r.get("donor_ids") or [])
        swaps = [results[k + j][0] for j in range(n)]
        k += n
        records.append({"example_id": r["example_id"], "margin": margin, "greedy": greedy, "swaps": swaps})
    if k != len(results) or len(records) != len(rows):
        raise WorkerError("scores and inputs do not line up")  # pragma: no cover
    write_jsonl(output, records)

    greedy_labels = [rec["greedy"] for rec in records]
    summary = {
        "inputs": len(records), "swapped": sum(bool(rec["swaps"]) for rec in records),
        "swap_scores": sum(len(rec["swaps"]) for rec in records), "unchanged_swap_tensors": unchanged,
        "greedy_attack": greedy_labels.count("attack"), "greedy_normal": greedy_labels.count("normal"),
        "greedy_other": sum(g not in ds.LABELS for g in greedy_labels),
        "greedy_disagrees_with_margin_sign": sum(rec["greedy"] in ds.LABELS and
                                                 (rec["greedy"] == "attack") != (rec["margin"] > 0) for rec in records),
        "model_sha256": fitj["model_sha256"], "view": view, "encoder_response": response, "device": device,
    }
    print("[v2_worker] score summary " + json.dumps(summary, sort_keys=True), file=sys.stderr, flush=True)
    return summary


# ------------------------------------------------------------------------------------------------------------- CLI

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit", help="train one detector")
    f.add_argument("--data", required=True, help="folder with train.jsonl and validation.jsonl")
    f.add_argument("--work", required=True, help="fresh folder for this fit (must not exist)")
    f.add_argument("--seed", required=True, type=int)
    f.add_argument("--view", required=True, choices=ds.V2_VIEWS)
    f.add_argument("--pilot", action="store_true", help="one-epoch rehearsal on a few training rows")
    s = sub.add_parser("score", help="score inputs with a finished fit")
    s.add_argument("--data", required=True, help="the fit's data folder (its train.jsonl)")
    s.add_argument("--work", required=True, help="the finished fit")
    s.add_argument("--inputs", required=True, help="JSONL of stripped inputs, optional donor_ids")
    s.add_argument("--output", required=True, help="JSONL to write")
    for p in (f, s):
        p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
        p.add_argument("--batch-size", type=int, default=8, help="rows per scoring batch (default %(default)s)")
    args = ap.parse_args(argv)
    if args.batch_size < 1:
        ap.error("--batch-size must be at least 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "fit":
            fit(args.data, args.work, args.seed, args.view, pilot=args.pilot, device=args.device,
                batch_size=args.batch_size)
        else:
            score(args.data, args.work, args.inputs, args.output, device=args.device, batch_size=args.batch_size)
    except (WorkerError, vm.WeightError) as e:
        print(f"[v2_worker] stopped: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
