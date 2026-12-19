"""The model side of the v2 worker (v2_worker.py): pinned weights, weight guards, checkpoints and margin scoring.

Runs in OpenTSLM's own environment (external/OpenTSLM/.venv). Nothing here trains; v2_worker.py does.

PinnedBackend   downloads unsloth/Llama-3.2-1B and the OpenTSLM 1B sleep checkpoint at pinned revisions, checks the
                SHA-256 of every large file before it is read, and builds OpenTSLM-SP in bfloat16 with SDPA attention,
                LoRA on (rank 16, alpha 32, dropout 0) and a tokenizer that pads on the right.
load_weights    loads encoder, projector and LoRA strictly: every tensor present, counts as expected, LoRA trained.
answer_logits   the logits after the prompt and a forced begin-of-text token, the position where the answer's word
                is predicted. margin = logit(attack) - logit(normal), in float32. Not a probability.
"""
import contextlib
import copy
import hashlib
import importlib.util
import os
from pathlib import Path

import torch

TRAINING = Path(__file__).resolve().parents[1]

PINS = {
    "llm": {
        "repo": "unsloth/Llama-3.2-1B",
        "revision": "9535bd9b1d1dea6acafbdc4813b728796aeb28da",
        "sha256": {"model.safetensors": "68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a",
                   "tokenizer.json": "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"},
        # small files, fixed by the pinned revision (git blob ids)
        "other": ("config.json", "generation_config.json", "special_tokens_map.json", "tokenizer_config.json"),
    },
    "start": {
        "repo": "OpenTSLM/llama-3.2-1b-sleep-sp",
        "revision": "1bd8744e27c0ccd16b2862a58a2e64f45d78cde1",
        "file": "model_checkpoint.pt",
        "sha256": "51397fd7954c7d4cd70d2dc6d62334669c1b8c22cc54968c18e1465f442c9896",
    },
}
BOS_ID, ATTACK_ID, NORMAL_ID, EOS_ID = 128000, 21208, 8416, 128001
EXPECTED_COUNTS = {"encoder": 76, "projector": 4, "lora": 224}   # tensors in the sleep checkpoint and in ours
LORA = {"lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.0}
PATCH_SIZE = 4
ENCODER_DEAD_BELOW = 0.01
CHECKPOINT_FORMAT = "night-shift-v2"


class WeightError(RuntimeError):
    """Wrong, missing or broken weights: the run must stop."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def tensor_digest(state: dict) -> str:
    """SHA-256 over the sorted names, dtypes, shapes and bytes of a dict of tensors."""
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().to("cpu").contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.flatten().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _launch():
    """training/launch.py, for encoder_response (one definition for v1 and v2)."""
    spec = importlib.util.spec_from_file_location("night_shift_launch", TRAINING / "launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def encoder_response(model) -> float:
    return _launch().encoder_response(model)


def check_encoder(model, when: str) -> float:
    """encoder_response, or WeightError if the encoder ignores the curve or the response is not finite."""
    r = encoder_response(model)
    if not (r == r and abs(r) != float("inf")) or r < ENCODER_DEAD_BELOW:
        raise WeightError(f"encoder response {r!r} {when}: dead below {ENCODER_DEAD_BELOW}, the model cannot read a curve")
    return r


def lora_parameters(model) -> dict:
    """{name: parameter} of the trainable LoRA weights, named as OpenTSLM saves them."""
    return {n: p for n, p in model.llm.named_parameters() if p.requires_grad and "lora_" in n}


def component_states(model) -> dict:
    return {"encoder": model.encoder.state_dict(), "projector": model.projector.state_dict(),
            "lora": {n: p.detach() for n, p in lora_parameters(model).items()}}


def component_digests(model) -> dict:
    return {k: tensor_digest(v) for k, v in component_states(model).items()}


def check_trainable(model) -> dict:
    """The trainable weights must be exactly the encoder, the projector and the LoRA adapters; the base stays frozen."""
    if not getattr(model, "lora_enabled", False):
        raise WeightError("LoRA is not enabled")
    lora = lora_parameters(model)
    llm_trainable = {n for n, p in model.llm.named_parameters() if p.requires_grad}
    if llm_trainable != set(lora):
        raise WeightError(f"base weights are trainable: {sorted(llm_trainable - set(lora))[:3]}")
    frozen = [n for n, p in list(model.encoder.named_parameters()) + list(model.projector.named_parameters())
              if not p.requires_grad]
    if frozen:
        raise WeightError(f"encoder or projector weights are frozen: {frozen[:3]}")
    return {"encoder": sum(1 for _ in model.encoder.parameters()),
            "projector": sum(1 for _ in model.projector.parameters()), "lora": len(lora)}


def load_weights(model, ckpt: dict, expected: dict, *, require_trained_lora: bool = True) -> dict:
    """Load encoder, projector and LoRA from `ckpt` strictly; return the loaded tensor counts.

    WeightError if any of the three is missing, a key is missing or extra, a shape differs, the counts differ from
    `expected`, a tensor is not finite, or (require_trained_lora) every LoRA B matrix is zero, which is what a fresh,
    untrained adapter looks like.
    """
    for key in ("encoder_state", "projector_state", "lora_state"):
        if key not in ckpt:
            raise WeightError(f"checkpoint lacks {key}")
    if not ckpt.get("lora_enabled", False):
        raise WeightError("checkpoint says LoRA was off")
    counts = {"encoder": len(ckpt["encoder_state"]), "projector": len(ckpt["projector_state"]),
              "lora": len(ckpt["lora_state"])}
    if counts != expected:
        raise WeightError(f"checkpoint tensor counts {counts}, expected {expected}")
    for part in ("encoder_state", "projector_state", "lora_state"):
        bad = [n for n, t in ckpt[part].items() if not torch.isfinite(t.float()).all()]
        if bad:
            raise WeightError(f"{part} has tensors that are not finite: {bad[:3]}")
    try:
        model.encoder.load_state_dict(ckpt["encoder_state"], strict=True)
        model.projector.load_state_dict(ckpt["projector_state"], strict=True)
    except RuntimeError as e:
        raise WeightError(f"encoder or projector does not match: {e}") from e
    lora = lora_parameters(model)
    if set(lora) != set(ckpt["lora_state"]):
        missing, extra = sorted(set(lora) - set(ckpt["lora_state"])), sorted(set(ckpt["lora_state"]) - set(lora))
        raise WeightError(f"LoRA keys differ: missing {missing[:3]}, extra {extra[:3]}")
    with torch.no_grad():
        for name, p in lora.items():
            src = ckpt["lora_state"][name]
            if tuple(src.shape) != tuple(p.shape):
                raise WeightError(f"LoRA {name}: shape {tuple(src.shape)}, model {tuple(p.shape)}")
            p.copy_(src.to(p.device, p.dtype))
    if require_trained_lora and all(float(p.detach().abs().max()) == 0.0 for n, p in lora.items() if "lora_B" in n):
        raise WeightError("every LoRA B matrix is zero: the adapters were not loaded or never trained")
    loaded = {"encoder": len(model.encoder.state_dict()), "projector": len(model.projector.state_dict()),
              "lora": len(lora)}
    if loaded != expected:
        raise WeightError(f"model tensor counts {loaded}, expected {expected}")
    return loaded


def save_checkpoint(model, path, meta: dict) -> str:
    """Write encoder, projector and LoRA (no optimizer, no pickled objects) plus `meta`; return the file's SHA-256.

    OpenTSLMSP.load_from_file reads the file as it reads its own checkpoints.
    """
    states = component_states(model)
    ckpt = {"format": CHECKPOINT_FORMAT, **meta,
            "encoder_state": {k: v.detach().cpu().clone() for k, v in states["encoder"].items()},
            "projector_state": {k: v.detach().cpu().clone() for k, v in states["projector"].items()},
            "lora_enabled": True,
            "lora_state": {k: v.detach().cpu().clone() for k, v in states["lora"].items()}}
    tmp = Path(str(path) + ".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    return sha256_file(path)


def read_checkpoint(path) -> dict:
    """A checkpoint written by save_checkpoint (tensors and plain values only)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise WeightError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    return ckpt


def verify_answer_tokens(tokenizer) -> dict:
    """The answers tokenize as begin-of-text plus one word (plus end-of-text when it is appended), with the ids the
    margin reads. WeightError otherwise: a mismatch means the margin would read the wrong logits."""
    eos = tokenizer.eos_token
    want = {"attack": [BOS_ID, ATTACK_ID], "normal": [BOS_ID, NORMAL_ID],
            "attack" + eos: [BOS_ID, ATTACK_ID, EOS_ID], "normal" + eos: [BOS_ID, NORMAL_ID, EOS_ID]}
    got = {text: list(tokenizer(text).input_ids) for text in want}
    if got != want:
        raise WeightError(f"answer tokens {got}, expected {want}")
    if tokenizer.padding_side != "right":
        raise WeightError(f"the tokenizer pads on the {tokenizer.padding_side}; OpenTSLM needs the right")
    return {"bos": BOS_ID, "attack": ATTACK_ID, "normal": NORMAL_ID, "eos": EOS_ID}


def collate(samples: list[dict]) -> list[dict]:
    """OpenTSLM's collate (pad each sample's series to a multiple of the patch size) on shallow copies."""
    from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate

    return extend_time_series_to_match_patch_size_and_aggregate([dict(s) for s in samples], patch_size=PATCH_SIZE)


def answer_logits(model, samples: list[dict]) -> torch.Tensor:
    """[B, vocab] float32 logits at the forced begin-of-text token that starts every answer.

    Each sample's prompt is embedded by OpenTSLM's pad_and_apply_batch (right padded), the begin-of-text embedding is
    placed right after the sample's last prompt position, and only that position goes through the output layer.
    """
    batch = collate(samples)
    with torch.no_grad():
        embeds, mask = model.pad_and_apply_batch(batch)
        B, L, H = embeds.shape
        lengths = mask.sum(dim=1).long()
        emb_layer = model.llm.get_input_embeddings()
        bos = emb_layer(torch.tensor([BOS_ID], device=embeds.device)).to(embeds.dtype)[0]
        x = torch.cat([embeds, embeds.new_zeros(B, 1, H)], dim=1)
        m = torch.cat([mask, mask.new_zeros(B, 1)], dim=1)
        rows = torch.arange(B, device=embeds.device)
        x[rows, lengths] = bos
        m[rows, lengths] = 1
        base = model.llm.get_base_model() if getattr(model, "lora_enabled", False) else model.llm
        hidden = base.model(inputs_embeds=x, attention_mask=m, return_dict=True).last_hidden_state
        return base.lm_head(hidden[rows, lengths]).float()


def margins(model, samples: list[dict], batch_size: int = 8) -> list[tuple[float, str]]:
    """[(margin, greedy)] per sample: logit(attack) - logit(normal) after the forced begin-of-text, and the single most
    likely next token over the whole vocabulary, decoded and stripped."""
    was_training = model.training
    model.eval()
    out = []
    try:
        for i in range(0, len(samples), batch_size):
            logits = answer_logits(model, samples[i:i + batch_size])
            margin = (logits[:, ATTACK_ID] - logits[:, NORMAL_ID]).tolist()
            top = logits.argmax(dim=1).tolist()
            out += [(float(mg), model.tokenizer.decode([t]).strip()) for mg, t in zip(margin, top)]
    finally:
        model.train(was_training)
    return out


def peak_gb() -> float:
    return float(torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else 0.0


@contextlib.contextmanager
def _load_as(dtype, attention: str):
    """Every AutoModelForCausalLM.from_pretrained call inside uses this number format and attention code."""
    from transformers import AutoModelForCausalLM

    raw = AutoModelForCausalLM.__dict__.get("from_pretrained")
    original = AutoModelForCausalLM.from_pretrained.__func__

    def forced(cls, *args, **kwargs):
        kwargs["torch_dtype"] = dtype
        kwargs["attn_implementation"] = attention
        return original(cls, *args, **kwargs)

    AutoModelForCausalLM.from_pretrained = classmethod(forced)
    try:
        yield
    finally:
        if raw is None:
            del AutoModelForCausalLM.from_pretrained
        else:
            AutoModelForCausalLM.from_pretrained = raw


class PinnedBackend:
    """The real weights: pinned, hash-checked, OpenTSLM-SP 1B on `device`."""

    expected_counts = EXPECTED_COUNTS

    def __init__(self, device: str):
        self.device = device
        self._llm_dir = None
        self._start = None
        self._provenance = None

    def _fetch(self):
        if self._provenance is not None:
            return
        from huggingface_hub import hf_hub_download

        llm, start = PINS["llm"], PINS["start"]
        seen = {}
        paths = {}
        for name in (*llm["sha256"], *llm["other"]):
            paths[name] = hf_hub_download(llm["repo"], name, revision=llm["revision"])
        for name, want in llm["sha256"].items():
            seen[name] = sha256_file(paths[name])
            if seen[name] != want:
                raise WeightError(f"{llm['repo']}/{name}: SHA-256 {seen[name]}, pinned {want}")
        dirs = {os.path.dirname(p) for p in paths.values()}
        if len(dirs) != 1 or not next(iter(dirs)).rstrip("/").endswith(llm["revision"]):
            raise WeightError(f"the base files are not in one snapshot of revision {llm['revision']}: {sorted(dirs)}")
        self._llm_dir = dirs.pop()
        start_path = hf_hub_download(start["repo"], start["file"], revision=start["revision"])
        got = sha256_file(start_path)
        if got != start["sha256"]:
            raise WeightError(f"{start['repo']}/{start['file']}: SHA-256 {got}, pinned {start['sha256']}")
        self._start = start_path
        self._provenance = {
            "llm": {"repo": llm["repo"], "revision": llm["revision"], "sha256": seen},
            "start": {"repo": start["repo"], "revision": start["revision"], "file": start["file"], "sha256": got},
            "dtype": "bfloat16", "attention": "sdpa", "lora": dict(LORA),
        }

    def provenance(self) -> dict:
        self._fetch()
        return copy.deepcopy(self._provenance)

    def base_model(self):
        """OpenTSLM-SP on the pinned base, LoRA on, encoder/projector/LoRA not yet loaded."""
        self._fetch()
        from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP

        with _load_as(torch.bfloat16, "sdpa"):
            model = OpenTSLMSP(llm_id=self._llm_dir, device=self.device)
        model.tokenizer.padding_side = "right"
        model.tokenizer.pad_token = model.tokenizer.eos_token
        attention = getattr(model.llm.config, "_attn_implementation", None)
        if attention != "sdpa" or model.llm.dtype != torch.bfloat16:
            raise WeightError(f"the base loaded with {attention} attention in {model.llm.dtype}")
        model.enable_lora(**LORA)
        return model

    def start_checkpoint(self) -> dict:
        """The sleep checkpoint (its SHA-256 checked before it is unpickled)."""
        self._fetch()
        return torch.load(self._start, map_location="cpu", weights_only=False)
