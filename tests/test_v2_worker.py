"""CPU tests of the v2 worker (training/cloud/v2_worker.py, v2_model.py) and the v2 prompts (HAIAttackQADataset.py).

They need torch, transformers and peft, so they run in OpenTSLM's environment (the repo's conftest needs the `hai`
package, which that environment lacks):

    external/OpenTSLM/.venv/bin/python -m pytest tests/test_v2_worker.py --noconftest -q

The model is a tiny random Llama with the real OpenTSLM encoder, projector, LoRA and prompt assembly, and a word
tokenizer that gives `attack`, `normal`, begin- and end-of-text the ids of the real one. No download, no GPU.
"""
import copy
import hashlib
import importlib.util
import json
import re
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from tests.training_helpers import make_examples  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _load_worker():
    spec = importlib.util.spec_from_file_location("night_shift_v2_worker", ROOT / "training" / "cloud" / "v2_worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _load_worker()
vm = W.vm
ds = W.ds

# ---------------------------------------------------------------------------------------------------------- fakes

EOS = "<|end_of_text|>"


class FakeTokenizer:
    """Words and punctuation to ids; begin-of-text first; the answer words and the specials get the real ids."""

    eos_token = EOS
    pad_token = EOS
    WORDS = {"attack": vm.ATTACK_ID, "normal": vm.NORMAL_ID}

    def __init__(self, padding_side="right", words=None):
        self.padding_side = padding_side
        self.words = dict(words or self.WORDS)
        self.names = {v: k for k, v in self.words.items()}

    def __len__(self):
        return 128256

    def _ids(self, text):
        ids = [vm.BOS_ID]
        for piece in re.split(r"(<\|end_of_text\|>)", text):
            if piece == EOS:
                ids.append(vm.EOS_ID)
                continue
            for w in re.findall(r"\w+|[^\w\s]", piece):
                ids.append(self.words.get(w, 1000 + zlib.crc32(w.encode()) % 60000))
        return ids

    def __call__(self, texts, return_tensors=None, padding=False, truncation=False):
        single = isinstance(texts, str)
        seqs = [self._ids(t) for t in ([texts] if single else texts)]
        if return_tensors is None:
            return SimpleNamespace(input_ids=seqs[0] if single else seqs)
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), vm.EOS_ID, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            sl = slice(0, len(s)) if self.padding_side == "right" else slice(width - len(s), width)
            ids[i, sl] = torch.tensor(s)
            mask[i, sl] = 1
        return SimpleNamespace(input_ids=ids, attention_mask=mask)

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(self.names.get(int(i), f"w{int(i)}") for i in ids)


BASE_SEED = 1234


def tiny_model(tokenizer=None):
    """OpenTSLM-SP with a 2-layer Llama (hidden 32, the real vocabulary size), LoRA on. Same base weights every call."""
    from opentslm.model.encoder.TransformerCNNEncoder import TransformerCNNEncoder
    from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP
    from opentslm.model.llm.TimeSeriesLLM import TimeSeriesLLM
    from opentslm.model.projector.MLPProjector import MLPProjector
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(BASE_SEED)
    cfg = LlamaConfig(vocab_size=128256, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=False)
    cfg._attn_implementation = "sdpa"
    model = OpenTSLMSP.__new__(OpenTSLMSP)
    TimeSeriesLLM.__init__(model, "cpu")
    model.tokenizer = tokenizer or FakeTokenizer()
    model.llm = LlamaForCausalLM(cfg).float()
    model.encoder = TransformerCNNEncoder(num_layers=1, ff_dim=64, num_heads=4)
    model.projector = MLPProjector(128, 32, "cpu")
    model.patch_size = 4
    model.lora_enabled = False
    model.original_llm = None
    for p in model.llm.parameters():
        p.requires_grad = False
    model.enable_lora(**vm.LORA)
    return model


def start_checkpoint_of(model, seed=7):
    """A 'pretrained' start: the model's encoder and projector, LoRA B filled with small random numbers."""
    g = torch.Generator().manual_seed(seed)
    lora = {n: (torch.randn(p.shape, generator=g) * 0.05 if "lora_B" in n else p.detach().clone())
            for n, p in vm.lora_parameters(model).items()}
    return {"encoder_state": {k: v.clone() for k, v in model.encoder.state_dict().items()},
            "projector_state": {k: v.clone() for k, v in model.projector.state_dict().items()},
            "lora_enabled": True, "lora_state": lora, "lora_config": {"r": 16}}


class TinyBackend:
    def __init__(self, patch=None):
        m = tiny_model()
        self.expected_counts = {"encoder": len(m.encoder.state_dict()), "projector": len(m.projector.state_dict()),
                                "lora": len(vm.lora_parameters(m))}
        self._start = start_checkpoint_of(m)
        self.patch = patch
        self.built = 0

    def provenance(self):
        return {"llm": {"repo": "tiny", "seed": BASE_SEED}}

    def base_model(self):
        self.built += 1
        m = tiny_model()
        if self.patch:
            self.patch(m)
        return m

    def start_checkpoint(self):
        return copy.deepcopy(self._start)


# ----------------------------------------------------------------------------------------------------------- data

LAYOUTS = {"P1-PC": [("target", "target"), ("measurement", "measurement"), ("command", "command")],
           "P1-LC": [("measurement", "level"), ("command", "first valve"), ("command", "second valve")],
           "P1-FC": [("measurement", "flow")]}


def make_rows(n_windows=4, length=64, seed=0, prefix="w"):
    """Small fit rows in the export format, three loops with different channel layouts, both labels."""
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(n_windows):
        for j, (loop, layout) in enumerate(LAYOUTS.items()):
            label = "attack" if (w + j) % 3 == 0 else "normal"
            kind = "attack" if label == "attack" or w % 2 == 0 else "normal"
            series = [{"role": role, "name": name, "scale": 2.0,
                       "values": (5 + 0.1 * np.cumsum(rng.normal(size=length))).round(4).tolist()}
                      for role, name in layout]
            rows.append({"example_id": f"{prefix}{w}/{loop}", "version": "21.03", "loop": loop,
                         "loop_name": f"loop {loop.lower()}", "split": "train", "label": label,
                         "attack_start_s": 12 if label == "attack" else -1, "scored": True,
                         "no_visible_change": False, "reacting": False, "window_kind": kind,
                         "answer": "" if (label == "attack" and w == 0) else f"It moves. Answer: {label}",
                         "series": series})
    return rows


def examples(seed):
    """make_examples rows with a `scale` (normal range) on every series, as the export writes."""
    rows = copy.deepcopy(make_examples(seed=seed))
    for r in rows:
        for s in r["series"]:
            s["scale"] = float(max(1.0, np.ptp(s["values"])))
    return rows


def lawful(rows, gain=0.5):
    """Rows whose first command follows du = gain * (target - measurement) exactly, so the law clause appears."""
    out = []
    for r in rows:
        r = copy.deepcopy(r)
        found = ds._law_series(r)
        if found is not None:
            t, m, u = (np.asarray(s["values"], dtype=float) for s in found)
            g = t - m
            new = np.concatenate([[u[0]], u[0] + np.cumsum(gain * g[1:])])
            found[2]["values"] = new.round(6).tolist()
            found[2]["scale"] = float(max(1.0, np.ptp(new)))
        out.append(r)
    return out


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def stripped(row, donors=None):
    out = {k: row[k] for k in ds.V2_INPUT_KEYS}
    if donors is not None:
        out["donor_ids"] = donors
    return out


# ------------------------------------------------------------------------------------------------ brute force

def brute_logits(model, sample):
    """Logits at a forced begin-of-text, from one full forward of the whole sequence (no batching, no shortcuts)."""
    model.eval()
    with torch.no_grad():
        emb, _ = model.pad_and_apply_batch(vm.collate([sample]))
        bos = model.llm.get_input_embeddings()(torch.tensor([[vm.BOS_ID]]))
        x = torch.cat([emb, bos], dim=1)
        return model.llm(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long)).logits[0, -1].float()


def two_continuations(model, sample):
    """log p(attack | prompt, BOS) - log p(normal | prompt, BOS), each from its own full continuation."""
    model.eval()
    out = {}
    with torch.no_grad():
        emb, _ = model.pad_and_apply_batch(vm.collate([sample]))
        for word in (vm.ATTACK_ID, vm.NORMAL_ID):
            tail = model.llm.get_input_embeddings()(torch.tensor([[vm.BOS_ID, word]]))
            x = torch.cat([emb, tail], dim=1)
            logits = model.llm(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long)).logits[0]
            out[word] = float(torch.log_softmax(logits[-2].float(), dim=-1)[word])
    return out[vm.ATTACK_ID] - out[vm.NORMAL_ID]


# ------------------------------------------------------------------------------------------------- prompts

LEGACY_ENV = {"HAI_SERIES_VIEW": "zsize", "HAI_TEXT_CLAUSES": "law", "HAI_ANSWER_ORDER": "label_only"}


def legacy_render(rows, monkeypatch):
    for k, v in LEGACY_ENV.items():
        monkeypatch.setenv(k, v)
    obj = object.__new__(ds.HAIAttackQADataset)
    obj.looprange_units = ds.quiet_units(rows)
    obj.control_laws = ds.fit_laws(rows)

    def render(row):
        items = obj._get_text_time_series_prompt_list(row)
        return (obj._get_pre_prompt(row).strip(), [z.get_text() for z in items], obj._get_post_prompt(row),
                [np.asarray(z.get_time_series(), dtype=np.float32) for z in items])
    return render


def test_main_view_is_the_legacy_zsize_law_label_only_prompt(monkeypatch):
    rows = lawful(examples(3))
    render = legacy_render(rows, monkeypatch)
    norms = ds.fit_v2_normalizers(rows)
    laws_seen = 0
    for row in rows:
        pre, texts, post, curves = render(row)
        got = ds.render_v2(row, "main", norms)
        assert (got["pre_prompt"], got["time_series_text"], got["post_prompt"]) == (pre, texts, post)
        assert all(np.array_equal(a, b) for a, b in zip(got["time_series"], curves))
        laws_seen += any("controller" in t for t in texts)
    assert laws_seen > 0, "the law clause should appear on some rows"


def test_curve_view_has_the_same_curves_and_fixed_digit_free_text():
    rows = examples(4) + make_rows(prefix="x")
    norms = ds.fit_v2_normalizers(rows)
    by_layout = {}
    for row in rows:
        main, curve = ds.render_v2(row, "main", norms), ds.render_v2(row, "curve", None)
        assert len(main["time_series"]) == len(curve["time_series"]) == len(row["series"])
        assert all(np.array_equal(a, b) for a, b in zip(main["time_series"], curve["time_series"]))
        assert "Its text says how large" in main["pre_prompt"] and "Its text says" not in curve["pre_prompt"]
        assert curve["pre_prompt"].endswith("answer with the one word 'attack' or 'normal'.")
        assert not any(c.isdigit() for t in curve["time_series_text"] for c in t)
        text = (curve["pre_prompt"].replace(row["loop_name"], "<loop>"), tuple(curve["time_series_text"]),
                curve["post_prompt"])
        key = (ds.v2_layout(row), len(row["series"][0]["values"]))     # the window length is fixed in the data
        assert by_layout.setdefault(key, text) == text
    assert len(by_layout) >= 3


@pytest.mark.parametrize("view", ds.V2_VIEWS)
def test_metadata_cannot_change_the_model_input(view):
    rows = lawful(examples(5))
    norms = ds.fit_v2_normalizers(rows)
    for row in rows[:12]:
        changed = {**row, "label": "normal" if row["label"] == "attack" else "attack", "answer": "Answer: attack",
                   "window_kind": "x", "attack_start_s": 1234, "scored": not row["scored"],
                   "no_visible_change": not row["no_visible_change"], "reacting": True, "split": "test",
                   "example_id": "other/" + row["example_id"], "flags": [1, 2], "explanation": "rises at 40",
                   "series": [{**s, "flag": "x"} for s in row["series"]]}
        a, b = ds.render_v2(row, view, norms), ds.render_v2(changed, view, norms)
        assert (a["pre_prompt"], a["time_series_text"], a["post_prompt"]) == \
               (b["pre_prompt"], b["time_series_text"], b["post_prompt"])
        assert all(np.array_equal(x, y) for x, y in zip(a["time_series"], b["time_series"]))


def test_structured_label_is_the_target_and_blank_explanations_train(monkeypatch):
    blank = {"example_id": "a", "label": "attack", "answer": ""}
    assert ds.structured_label(blank) == "attack"
    for bad in (None, "", "Attack", "unknown"):
        with pytest.raises(ValueError):
            ds.structured_label({"example_id": "a", "label": bad})
    with pytest.raises(ValueError):
        ds.label_only(blank["answer"])           # the old parser rejects the row the new target keeps
    eos = "</s>"
    row = make_rows()[0]
    assert row["answer"] == "" and W.train_sample(row, "main", ds.fit_v2_normalizers(make_rows()), eos)["answer"] == \
        "attack" + eos


def test_legacy_class_can_learn_the_structured_label(monkeypatch):
    obj = object.__new__(ds.HAIAttackQADataset)
    row = {"example_id": "a", "label": "attack", "answer": ""}
    monkeypatch.setenv("HAI_TARGET", "label")
    monkeypatch.setenv("HAI_ANSWER_ORDER", "label_only")
    assert obj._get_answer(row) == "attack"
    monkeypatch.setenv("HAI_ANSWER_ORDER", "label_last")
    with pytest.raises(RuntimeError):
        obj._get_answer(row)
    monkeypatch.delenv("HAI_TARGET")
    assert obj._get_answer({"answer": "x. Answer: normal"}) == "x. Answer: normal"   # default unchanged


def test_model_input_rejects_broken_series():
    row = make_rows()[0]
    no_scale = copy.deepcopy(row)
    del no_scale["series"][0]["scale"]
    nan = copy.deepcopy(row)
    nan["series"][1]["values"][40] = float("nan")
    short = copy.deepcopy(row)
    for s in short["series"]:
        s["values"] = s["values"][:20]
    for bad in (no_scale, nan, short, {**row, "series": []}, {k: v for k, v in row.items() if k != "loop_name"}):
        with pytest.raises(ValueError):
            ds.v2_model_input(bad)


# ---------------------------------------------------------------------------------------------------- scoring

@pytest.fixture(scope="module")
def scored_model():
    m = tiny_model()
    vm.load_weights(m, start_checkpoint_of(m), TinyBackend().expected_counts)
    m.eval()
    rows = make_rows(n_windows=2)
    norms = ds.fit_v2_normalizers(rows)
    return m, [ds.render_v2(r, "main", norms) for r in rows]


def test_margin_equals_brute_force_and_two_continuations(scored_model):
    model, samples = scored_model
    got = vm.margins(model, samples, batch_size=4)
    for sample, (margin, greedy) in zip(samples, got):
        logits = brute_logits(model, sample)
        assert margin == pytest.approx(float(logits[vm.ATTACK_ID] - logits[vm.NORMAL_ID]), abs=1e-4)
        assert margin == pytest.approx(two_continuations(model, sample), abs=1e-4)
        assert greedy == model.tokenizer.decode([int(logits.argmax())]).strip()
    assert len({round(m, 6) for m, _ in got}) > 1


def test_margins_do_not_depend_on_batch_size_or_padding(scored_model):
    model, samples = scored_model     # three loops with 3, 3 and 1 series: very different lengths
    one = [m for m, _ in vm.margins(model, samples, batch_size=1)]
    for size in (2, 4, len(samples)):
        assert np.allclose([m for m, _ in vm.margins(model, samples, batch_size=size)], one, atol=1e-4)
    assert np.allclose([m for m, _ in vm.margins(model, samples[::-1], batch_size=3)], one[::-1], atol=1e-4)


class _Boost(torch.nn.Module):
    """The output layer with one token pushed far above all others."""

    def __init__(self, inner, token):
        super().__init__()
        self.inner, self.token = inner, token

    def forward(self, x):
        y = self.inner(x).clone()
        y[..., self.token] += 1e4
        return y


@pytest.mark.parametrize("token,word", [(5, "w5"), (vm.NORMAL_ID, "normal"), (vm.ATTACK_ID, "attack")])
def test_greedy_is_the_top_token_and_can_disagree_with_the_margin(scored_model, token, word):
    model, samples = scored_model
    base = model.llm.get_base_model()
    before = vm.margins(model, samples)
    head = base.lm_head
    base.lm_head = _Boost(head, token)
    try:
        after = vm.margins(model, samples)
        assert all(g == word for _, g in after)
        for (m0, _), (m1, _), s in zip(before, after, samples):
            logits = brute_logits(model, s)
            assert int(logits.argmax()) == token
            assert m1 == pytest.approx(float(logits[vm.ATTACK_ID] - logits[vm.NORMAL_ID]), abs=1e-2)
            if token == 5:
                assert m1 == pytest.approx(m0, abs=1e-4)     # the margin ignores every other token
    finally:
        base.lm_head = head


def test_answer_tokens_are_checked():
    assert vm.verify_answer_tokens(FakeTokenizer()) == {"bos": vm.BOS_ID, "attack": vm.ATTACK_ID,
                                                        "normal": vm.NORMAL_ID, "eos": vm.EOS_ID}
    with pytest.raises(vm.WeightError):
        vm.verify_answer_tokens(FakeTokenizer(words={"attack": 99, "normal": vm.NORMAL_ID}))
    with pytest.raises(vm.WeightError):
        vm.verify_answer_tokens(FakeTokenizer(padding_side="left"))


def test_weights_are_loaded_strictly():
    m = tiny_model()
    counts = TinyBackend().expected_counts
    good = start_checkpoint_of(m)
    assert vm.load_weights(m, good, counts) == counts
    assert vm.check_trainable(m) == counts
    missing = copy.deepcopy(good)
    missing["lora_state"].pop(next(iter(missing["lora_state"])))
    untrained = copy.deepcopy(good)
    for n in untrained["lora_state"]:
        if "lora_B" in n:
            untrained["lora_state"][n].zero_()
    nan = copy.deepcopy(good)
    next(iter(nan["encoder_state"].values())).fill_(float("nan"))
    renamed = copy.deepcopy(good)
    renamed["lora_state"] = {"module." + k: v for k, v in renamed["lora_state"].items()}
    no_lora = {k: v for k, v in good.items() if k != "lora_state"}
    for bad in (missing, untrained, nan, renamed, no_lora, {**good, "lora_enabled": False}):
        with pytest.raises(vm.WeightError):
            vm.load_weights(tiny_model(), bad, counts)


def test_a_dead_encoder_is_refused():
    m = tiny_model()
    with torch.no_grad():
        for p in m.projector.parameters():
            p.zero_()
        m.projector.projector[1].bias.fill_(1.0)
    with pytest.raises(vm.WeightError):
        vm.check_encoder(m, "in the test")


def test_checkpoints_round_trip_and_hash(tmp_path):
    m = tiny_model()
    vm.load_weights(m, start_checkpoint_of(m), TinyBackend().expected_counts)
    sha = vm.save_checkpoint(m, tmp_path / "m.pt", {"epoch": 4})
    assert sha == hashlib.sha256((tmp_path / "m.pt").read_bytes()).hexdigest()
    ckpt = vm.read_checkpoint(tmp_path / "m.pt")
    assert ckpt["epoch"] == 4 and ckpt["lora_enabled"] is True
    fresh = tiny_model()
    vm.load_weights(fresh, ckpt, TinyBackend().expected_counts)
    assert vm.component_digests(fresh) == vm.component_digests(m)
    # OpenTSLM's own loader reads it too
    other = tiny_model()
    other.load_from_file(str(tmp_path / "m.pt"))
    assert vm.component_digests(other) == vm.component_digests(m)


# ------------------------------------------------------------------------------------------------- fit + score

@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    base = tmp_path_factory.mktemp("v2")
    data = base / "data"
    data.mkdir()
    train, monitor = make_rows(n_windows=4, seed=1, prefix="t"), make_rows(n_windows=2, seed=2, prefix="m")
    write_jsonl(data / "train.jsonl", train)
    write_jsonl(data / "validation.jsonl", monitor)
    backend = TinyBackend()
    result = W.fit(data, base / "work", seed=3, view="main", backend=backend, device="cpu")
    return SimpleNamespace(base=base, data=data, work=base / "work", train=train, monitor=monitor,
                           backend=backend, result=result)


def test_fit_writes_the_scheduled_last_epoch_and_its_record(fitted):
    r, work = fitted.result, fitted.work
    on_disk = json.loads((work / "fit.json").read_text())
    assert on_disk == json.loads(json.dumps(r))
    assert r["model_sha256"] == hashlib.sha256((work / "model.pt").read_bytes()).hexdigest()
    assert (r["seed"], r["view"], r["epochs"], r["pilot"]) == (3, "main", 4, False)
    assert isinstance(r["step_seconds"], float) and r["step_seconds"] > 0
    assert isinstance(r["peak_gb"], float) and r["peak_gb"] >= 0
    n = len(fitted.train)
    assert (r["steps"], r["steps_per_epoch"], r["warmup_steps"]) == (4 * n, n, int(0.03 * 4 * n))
    assert [h["epoch"] for h in r["history"]] == [1, 2, 3, 4]
    assert [h["checkpoint"] for h in r["history"]] == ["epochs/epoch_1.pt", "epochs/epoch_2.pt",
                                                        "epochs/epoch_3.pt", "model.pt"]
    for h in r["history"]:
        assert h["sha256"] == hashlib.sha256((work / h["checkpoint"]).read_bytes()).hexdigest()
        assert np.isfinite(h["train_loss"]) and np.isfinite(h["monitor_loss"]) and h["encoder_response"] >= 0.01
    final = vm.read_checkpoint(work / "model.pt")
    assert (final["epoch"], final["step"], final["total_steps"]) == (4, 4 * n, 4 * n)
    assert r["history"][-1]["lr_end"] == [0.0, 0.0, 0.0]          # linear decay reached zero exactly at the end
    assert r["start"]["digests"] != r["final"]["digests"]          # it trained
    assert r["final"]["reload_max_abs_diff"] <= W.RELOAD_ATOL
    assert r["data"]["train_rows"] == n and r["data"]["monitor_rows"] == len(fitted.monitor)
    assert r["data"]["train_sha256"] == hashlib.sha256((fitted.data / "train.jsonl").read_bytes()).hexdigest()
    lines = [json.loads(x) for x in (work / "monitor_scores.jsonl").read_text().splitlines()]
    assert [x["example_id"] for x in lines] == [m["example_id"] for m in fitted.monitor]
    assert all(np.isfinite(x["margin"]) for x in lines)


def test_fit_needs_a_fresh_work_folder(fitted):
    with pytest.raises(W.WorkerError):
        W.fit(fitted.data, fitted.work, seed=0, view="main", backend=fitted.backend, device="cpu")
    assert W.main(["fit", "--data", str(fitted.data), "--work", str(fitted.work), "--seed", "0",
                   "--view", "main", "--device", "cpu"]) == 2


def test_score_reloads_the_fit_and_swaps_curves_only(fitted, tmp_path):
    rows = fitted.monitor                       # 2 windows x 3 loops
    by_loop = {}
    for r in rows:
        by_loop.setdefault(r["loop"], []).append(r["example_id"])
    inputs = []
    for r in rows:
        same = by_loop[r["loop"]]
        other = [i for i in same if i != r["example_id"]][0]
        donors = [other, r["example_id"], other] if r["loop"] != "P1-FC" else None
        inputs.append(stripped(r, donors))
    write_jsonl(tmp_path / "in.jsonl", inputs)
    summary = W.score(fitted.data, fitted.work, tmp_path / "in.jsonl", tmp_path / "out" / "scores.jsonl",
                      backend=fitted.backend, device="cpu")
    out = [json.loads(x) for x in (tmp_path / "out" / "scores.jsonl").read_text().splitlines()]
    assert [o["example_id"] for o in out] == [i["example_id"] for i in inputs]
    assert all(set(o) == {"example_id", "margin", "greedy", "swaps"} for o in out)
    assert all(isinstance(o["margin"], float) and isinstance(o["greedy"], str) for o in out)
    monitor = {json.loads(x)["example_id"]: json.loads(x)["margin"]
               for x in (fitted.work / "monitor_scores.jsonl").read_text().splitlines()}
    model = fitted.backend.base_model()
    vm.load_weights(model, vm.read_checkpoint(fitted.work / "model.pt"), fitted.backend.expected_counts)
    norms = ds.fit_v2_normalizers(fitted.train)
    rendered = {r["example_id"]: ds.render_v2(r, "main", norms) for r in rows}
    for inp, o in zip(inputs, out):
        assert o["margin"] == pytest.approx(monitor[o["example_id"]], abs=1e-5)   # same model as the fit's
        logits = brute_logits(model, rendered[o["example_id"]])
        assert o["margin"] == pytest.approx(float(logits[vm.ATTACK_ID] - logits[vm.NORMAL_ID]), abs=1e-4)
        if inp.get("donor_ids") is None:
            assert o["swaps"] == []
            continue
        assert len(o["swaps"]) == 3 and all(isinstance(s, float) for s in o["swaps"])
        assert o["swaps"][1] == pytest.approx(o["margin"], abs=1e-5)        # control: its own curves
        assert o["swaps"][0] == pytest.approx(o["swaps"][2], abs=1e-5)
        donor = rendered[inp["donor_ids"][0]]
        manual = {**rendered[o["example_id"]], "time_series": donor["time_series"]}
        expect = brute_logits(model, manual)
        assert o["swaps"][0] == pytest.approx(float(expect[vm.ATTACK_ID] - expect[vm.NORMAL_ID]), abs=1e-4)
        assert o["swaps"][0] != pytest.approx(o["margin"], abs=1e-6)       # the curves matter to this model
    assert summary["inputs"] == len(inputs) and summary["swap_scores"] == 3 * 4
    assert summary["unchanged_swap_tensors"] == 4


def test_swap_keeps_the_prompt_tokens_and_changes_the_tensors(fitted):
    norms = ds.fit_v2_normalizers(fitted.train)
    a, b = [ds.render_v2(r, "main", norms) for r in fitted.monitor if r["loop"] == "P1-PC"]
    s = W.swap_sample(a, b)
    tok = FakeTokenizer()
    texts = lambda x: [x["pre_prompt"], *x["time_series_text"], x["post_prompt"]]   # noqa: E731
    assert tok(texts(s), return_tensors="pt").input_ids.tolist() == tok(texts(a), return_tensors="pt").input_ids.tolist()
    assert not any(np.array_equal(x, y) for x, y in zip(s["time_series"], a["time_series"]))
    assert all(np.array_equal(x, y) for x, y in zip(s["time_series"], b["time_series"]))


@pytest.mark.parametrize("case", ["label", "unknown_donor", "two_donors", "other_loop", "duplicate"])
def test_score_refuses_bad_inputs(fitted, tmp_path, case):
    rows = [stripped(r) for r in fitted.monitor]
    pc = [r["example_id"] for r in rows if r["loop"] == "P1-PC"]
    lc = [r["example_id"] for r in rows if r["loop"] == "P1-LC"]
    if case == "label":
        rows[0]["label"] = "attack"
    elif case == "unknown_donor":
        rows[0]["donor_ids"] = ["nope", pc[1], pc[1]]
    elif case == "two_donors":
        rows[0]["donor_ids"] = [pc[1], pc[1]]
    elif case == "other_loop":
        i = next(k for k, r in enumerate(rows) if r["example_id"] == pc[0])
        rows[i]["donor_ids"] = [lc[0], lc[1], lc[0]]
    else:
        rows.append(rows[0])
    write_jsonl(tmp_path / "in.jsonl", rows)
    with pytest.raises(W.WorkerError):
        W.score(fitted.data, fitted.work, tmp_path / "in.jsonl", tmp_path / "out.jsonl",
                backend=fitted.backend, device="cpu")
    assert not (tmp_path / "out.jsonl").exists()


def test_score_refuses_another_model_or_other_training_data(fitted, tmp_path):
    import shutil

    write_jsonl(tmp_path / "in.jsonl", [stripped(r) for r in fitted.monitor])
    work = tmp_path / "work"
    shutil.copytree(fitted.work, work)
    with open(work / "model.pt", "ab") as f:
        f.write(b"\0")
    with pytest.raises(vm.WeightError):
        W.score(fitted.data, work, tmp_path / "in.jsonl", tmp_path / "o.jsonl", backend=fitted.backend, device="cpu")
    data = tmp_path / "data"
    data.mkdir()
    write_jsonl(data / "train.jsonl", fitted.train[1:])
    with pytest.raises(W.WorkerError):
        W.score(data, fitted.work, tmp_path / "in.jsonl", tmp_path / "o.jsonl", backend=fitted.backend, device="cpu")
    fitj = json.loads((fitted.work / "fit.json").read_text())
    work2 = tmp_path / "work2"
    shutil.copytree(fitted.work, work2)
    fitj["final"]["digests"]["lora"] = "0" * 64
    (work2 / "fit.json").write_text(json.dumps(fitj))
    with pytest.raises(vm.WeightError):
        W.score(fitted.data, work2, tmp_path / "in.jsonl", tmp_path / "o.jsonl", backend=fitted.backend, device="cpu")


def test_curve_view_fit_and_pilot(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    train = make_rows(n_windows=20, seed=5, prefix="t")
    write_jsonl(data / "train.jsonl", train)
    write_jsonl(data / "validation.jsonl", make_rows(n_windows=3, seed=6, prefix="m"))
    r = W.fit(data, tmp_path / "work", seed=0, view="curve", pilot=True, backend=TinyBackend(), device="cpu")
    assert (r["epochs"], r["pilot"], r["view"]) == (1, True, "curve")
    assert r["data"]["train_rows"] < len(train) and 0 < r["data"]["train_attack_rows"] < r["data"]["train_rows"]
    assert r["steps"] == r["data"]["train_rows"]
    assert not list((tmp_path / "work" / "epochs").iterdir())
    pick = W.pilot_subset(train, 0, 2, 4)
    assert sum(p["label"] == "attack" for p in pick) == 2 and len(pick) == 6
    assert max(len(p["series"]) for p in pick) == 3


def test_nonfinite_loss_stops_the_fit(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_jsonl(data / "train.jsonl", make_rows(n_windows=2, prefix="t"))
    write_jsonl(data / "validation.jsonl", make_rows(n_windows=1, prefix="m"))

    def poison(model):
        original = model.compute_loss
        model.compute_loss = lambda batch: original(batch) * float("nan")

    with pytest.raises(W.NonFiniteError):
        W.fit(data, tmp_path / "work", seed=0, view="main", backend=TinyBackend(patch=poison), device="cpu")
    assert not (tmp_path / "work" / "fit.json").exists()


def test_cli_arguments():
    a = W.parse_args(["fit", "--data", "d", "--work", "w", "--seed", "2", "--view", "curve", "--pilot"])
    assert (a.command, a.seed, a.view, a.pilot, a.device) == ("fit", 2, "curve", True, "auto")
    b = W.parse_args(["score", "--data", "d", "--work", "w", "--inputs", "i", "--output", "o"])
    assert (b.command, b.inputs, b.output, b.batch_size) == ("score", "i", "o", 8)
    with pytest.raises(SystemExit):
        W.parse_args(["fit", "--data", "d", "--work", "w", "--seed", "2", "--view", "zscore"])


def test_pins_match_the_plan():
    assert vm.PINS["llm"]["revision"] == "9535bd9b1d1dea6acafbdc4813b728796aeb28da"
    assert vm.PINS["start"]["revision"] == "1bd8744e27c0ccd16b2862a58a2e64f45d78cde1"
    assert (vm.BOS_ID, vm.ATTACK_ID, vm.NORMAL_ID) == (128000, 21208, 8416)
    assert vm.EXPECTED_COUNTS == {"encoder": 76, "projector": 4, "lora": 224}
    assert (W.EPOCHS, W.WARMUP_FRAC, W.LR_ENCODER, W.LR_PROJECTOR, W.LR_LORA) == (4, 0.03, 2e-5, 1e-4, 1e-4)
    assert int(W.WARMUP_FRAC * W.EPOCHS * 3850) == 462


def test_pinned_backend_checks_hashes_and_loads_bf16_sdpa_lora(tmp_path, monkeypatch):
    """PinnedBackend on a fake local snapshot: hashes checked, bfloat16 + SDPA, LoRA on, right padding."""
    import huggingface_hub
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    rev, start_rev = "a" * 40, "b" * 40
    snap, start = tmp_path / "llm" / "snapshots" / rev, tmp_path / "start" / "snapshots" / start_rev
    snap.mkdir(parents=True)
    start.mkdir(parents=True)
    vocab = {w: i for i, w in enumerate(["<unk>", "<s>", "</s>", "attack", "normal", "Answer", ":"])}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                            padding_side="left").save_pretrained(snap)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                 num_attention_heads=4, num_key_value_heads=2)).save_pretrained(snap)
    for name in vm.PINS["llm"]["other"]:
        if not (snap / name).exists():
            (snap / name).write_text("{}")
    torch.save({"lora_enabled": True}, start / "model_checkpoint.pt")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()   # noqa: E731
    pins = copy.deepcopy(vm.PINS)
    pins["llm"].update(revision=rev, sha256={"model.safetensors": sha(snap / "model.safetensors"),
                                            "tokenizer.json": sha(snap / "tokenizer.json")})
    pins["start"].update(revision=start_rev, sha256=sha(start / "model_checkpoint.pt"))
    monkeypatch.setattr(vm, "PINS", pins)

    def download(repo, name, revision):
        assert revision == (rev if repo == pins["llm"]["repo"] else start_rev)
        return str((snap if repo == pins["llm"]["repo"] else start) / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    backend = vm.PinnedBackend("cpu")
    model = backend.base_model()
    assert model.llm.get_base_model().config._attn_implementation == "sdpa"
    assert model.llm.get_base_model().dtype == torch.bfloat16
    assert model.tokenizer.padding_side == "right" and model.tokenizer.pad_token == "</s>"
    assert model.lora_enabled and len(vm.lora_parameters(model)) == 7 * 2
    prov = backend.provenance()
    assert prov["llm"]["revision"] == rev and prov["llm"]["sha256"] == pins["llm"]["sha256"]
    assert backend.start_checkpoint() == {"lora_enabled": True}
    from transformers import AutoModelForCausalLM
    assert "from_pretrained" not in AutoModelForCausalLM.__dict__ or \
        not isinstance(AutoModelForCausalLM.__dict__["from_pretrained"], classmethod) or \
        AutoModelForCausalLM.__dict__["from_pretrained"].__func__.__name__ != "forced"   # the patch is undone
    with open(snap / "model.safetensors", "ab") as f:
        f.write(b"\0")
    with pytest.raises(vm.WeightError):
        vm.PinnedBackend("cpu").base_model()


# ------------------------------------------------------------------------- health, recovery, pause and resume

def fit_cli(data, work, *extra, seed=3, view="main"):
    return W.main(["fit", "--data", str(data), "--work", str(work), "--seed", str(seed), "--view", view,
                   "--device", "cpu", *extra])


@pytest.fixture
def tiny_backend(monkeypatch, fitted):
    """Every fit started by the CLI uses the tiny model."""
    monkeypatch.setattr(vm, "PinnedBackend", lambda device: fitted.backend)
    return fitted.backend


def test_fit_logs_health_keeps_a_healthy_recovery_and_records_it(fitted):
    r, work = fitted.result, fitted.work
    lines = [json.loads(x) for x in (work / "health.jsonl").read_text().splitlines()]
    n = r["steps_per_epoch"]
    assert [x["step"] for x in lines] == [0, n, 2 * n, 3 * n, 4 * n]
    assert [x["reason"] for x in lines] == ["start", "epoch", "epoch", "epoch", "epoch"]
    assert all(np.isfinite(x["pair_median"]) and 0 <= x["tv10"] <= 1 for x in lines)
    h = r["health"]
    assert h["probes"] == 5 and h["final_status"] == lines[-1]["status"]
    assert h["panel_size"] == lines[0]["n"] and h["every"] == 250
    assert r["optimizer"]["lr_encoder"] == 2e-5 and r["deterministic"] is True and r["resumes"] == []
    assert {"v2_worker_health.py", "v2_worker_recovery.py", "v2_worker.py", "v2_model.py"} <= set(r["code"])
    assert not (work / "failed.json").exists() and not (work / "model.pt.pending").exists()
    rec = W.vr.load(work / "recovery.pt")
    last_healthy = max(x["step"] for x in lines if x["status"] == "healthy")
    assert rec["step"] == last_healthy and rec["identity"]["seed"] == 3
    assert {"python", "numpy", "torch"} <= set(rec["rng"]) and rec["scheduler"]["last_epoch"] == last_healthy


def test_pause_and_resume_match_the_uninterrupted_fit(fitted, tmp_path, tiny_backend):
    work = tmp_path / "work"
    assert fit_cli(fitted.data, work, "--stop-after", "5") == 0
    paused = json.loads((work / "paused.json").read_text())
    assert paused["step"] == 5 and paused["total_steps"] == fitted.result["steps"]
    assert not (work / "fit.json").exists() and not (work / "model.pt").exists()
    assert paused["recovery_sha256"] == hashlib.sha256((work / "recovery.pt").read_bytes()).hexdigest()
    assert [m["example_id"] for m in paused["monitor_margins"]] == [m["example_id"] for m in fitted.monitor[:8]]
    assert len(paused["digests"]) == 3
    steps = [json.loads(x)["step"] for x in (work / "health.jsonl").read_text().splitlines()]
    assert steps == [0, 5]                                  # the extra probe only for --stop-after
    assert fit_cli(fitted.data, work, "--resume", "--stop-after", "30") == 0     # into the third epoch
    assert (work / "paused_5.json").exists()
    assert json.loads((work / "paused.json").read_text())["step"] == 30
    assert fit_cli(fitted.data, work, "--resume") == 0
    r = json.loads((work / "fit.json").read_text())
    assert r["final"]["digests"] == fitted.result["final"]["digests"]       # bit for bit the same training
    assert [h["train_loss"] for h in r["history"]] == [h["train_loss"] for h in fitted.result["history"]]
    assert (work / "monitor_scores.jsonl").read_text() == (fitted.work / "monitor_scores.jsonl").read_text()
    assert [(x["step"], x["paused"]) for x in r["resumes"]] == [(5, True), (30, True)]
    assert all(x["margin_max_abs_diff"] <= W.PAUSE_ATOL for x in r["resumes"])
    assert not (work / "paused.json").exists()
    assert fit_cli(fitted.data, work, "--resume") == 2                 # finished: nothing to resume


def test_resume_after_a_crash_without_a_pause(fitted, tmp_path):
    work = tmp_path / "work"
    W.fit(fitted.data, work, seed=3, view="main", backend=fitted.backend, device="cpu", stop_after=13)
    (work / "paused.json").unlink()                     # as if the process died right after the probe
    r = W.fit(fitted.data, work, seed=3, view="main", backend=fitted.backend, device="cpu", resume=True)
    assert r["final"]["digests"] == fitted.result["final"]["digests"]
    assert r["resumes"] == [{"step": 13, "paused": False}]


@pytest.mark.parametrize("case", ["seed", "view", "pilot", "data", "no_work", "no_recovery", "failed", "early_stop",
                                  "margins", "nan_margin", "digests", "recovery_changed", "fresh_exists", "past_end"])
def test_resume_and_pause_refusals(fitted, tmp_path, case):
    work = tmp_path / "work"
    kw = dict(seed=3, view="main", backend=fitted.backend, device="cpu")
    if case == "past_end":
        with pytest.raises(W.WorkerError):
            W.fit(fitted.data, work, stop_after=fitted.result["steps"], **kw)
        assert not work.exists()
        return
    if case == "no_work":
        with pytest.raises(W.WorkerError):
            W.fit(fitted.data, work, resume=True, **kw)
        return
    W.fit(fitted.data, work, stop_after=6, **kw)
    if case == "fresh_exists":
        with pytest.raises(W.WorkerError):
            W.fit(fitted.data, work, **kw)
        return
    data = fitted.data
    paused = json.loads((work / "paused.json").read_text())
    if case == "seed":
        kw["seed"] = 4
    elif case == "view":
        kw["view"] = "curve"
    elif case == "pilot":
        kw["pilot"] = True
    elif case == "data":
        data = tmp_path / "data"
        data.mkdir()
        write_jsonl(data / "train.jsonl", fitted.train[:-1])
        (data / "validation.jsonl").write_text((fitted.data / "validation.jsonl").read_text())
    elif case == "no_recovery":
        (work / "recovery.pt").unlink()
    elif case == "failed":
        (work / "failed.json").write_text("{}")
    elif case == "early_stop":
        kw["stop_after"] = 6
    elif case == "margins":
        paused["monitor_margins"][0]["margin"] += 0.5
    elif case == "nan_margin":
        paused["monitor_margins"][-1]["margin"] = float("nan")
    elif case == "digests":
        paused["digests"]["encoder"] = "0" * 64
    elif case == "recovery_changed":
        with open(work / "recovery.pt", "ab") as f:
            f.write(b"\0")
    (work / "paused.json").write_text(json.dumps(paused))
    with pytest.raises((W.WorkerError, vm.WeightError)):
        W.fit(data, work, resume=True, **kw)
    assert not (work / "fit.json").exists() and not (work / "model.pt").exists()
    assert (work / "failed.json").exists() == (case == "failed")       # a refused resume does not fail the job


def test_two_consecutive_severe_probes_stop_without_promotion(fitted, tmp_path, monkeypatch):
    monkeypatch.setattr(W.vh, "SEVERE_PAIR", 1e9)
    monkeypatch.setattr(W.vh, "SEVERE_TV10", -1.0)
    work = tmp_path / "work"
    with pytest.raises(W.vh.HealthError):
        W.fit(fitted.data, work, seed=3, view="main", backend=fitted.backend, device="cpu")
    lines = [json.loads(x) for x in (work / "health.jsonl").read_text().splitlines()]
    assert [x["status"] for x in lines] == ["severe", "severe"]
    failed = json.loads((work / "failed.json").read_text())
    assert failed["step"] == fitted.result["steps_per_epoch"] and "HealthError" in failed["error"]
    assert not any((work / f).exists() for f in ("fit.json", "model.pt", "model.pt.pending", "recovery.pt"))
    with pytest.raises(W.WorkerError):
        W.fit(fitted.data, work, seed=3, view="main", backend=fitted.backend, device="cpu", resume=True)


def test_warnings_keep_the_last_healthy_recovery_and_refuse_a_pause(fitted, tmp_path, monkeypatch):
    real, calls = W.vh.classify, []

    def classify(stats):                      # the first two probes as measured, every later one a warning
        calls.append(1)
        return real(stats) if len(calls) <= 2 else "warning"

    monkeypatch.setattr(W.vh, "classify", classify)
    work = tmp_path / "work"
    r = W.fit(fitted.data, work, seed=3, view="main", backend=fitted.backend, device="cpu")
    n = r["steps_per_epoch"]
    assert r["health"]["warnings"] == 3 and r["health"]["final_status"] == "warning"
    assert W.vr.load(work / "recovery.pt")["step"] == n                 # probes 0 and n healthy, then warnings
    calls.clear()
    work2 = tmp_path / "work2"
    assert fit_cli_backend(fitted, work2, monkeypatch, "--stop-after", str(2 * n)) == 2
    assert not (work2 / "paused.json").exists() and not (work2 / "failed.json").exists()
    assert W.vr.load(work2 / "recovery.pt")["step"] == n


def fit_cli_backend(fitted, work, monkeypatch, *extra):
    monkeypatch.setattr(vm, "PinnedBackend", lambda device: fitted.backend)
    return fit_cli(fitted.data, work, *extra)


def test_cli_resume_and_stop_after_arguments():
    a = W.parse_args(["fit", "--data", "d", "--work", "w", "--seed", "2", "--view", "main", "--resume",
                      "--stop-after", "25"])
    assert (a.resume, a.stop_after) == (True, 25)
    b = W.parse_args(["fit", "--data", "d", "--work", "w", "--seed", "2", "--view", "main"])
    assert (b.resume, b.stop_after) == (False, None)
    assert W.main(["fit", "--data", "d", "--work", "w", "--seed", "2", "--view", "main", "--stop-after", "0"]) == 2


def test_pilot_pauses_after_25_updates_and_finishes_on_resume(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_jsonl(data / "train.jsonl", make_rows(n_windows=20, seed=5, prefix="t"))
    write_jsonl(data / "validation.jsonl", make_rows(n_windows=3, seed=6, prefix="m"))
    kw = dict(seed=0, view="curve", pilot=True, backend=TinyBackend(), device="cpu")
    p = W.fit(data, tmp_path / "work", stop_after=25, **kw)
    assert (p["step"], p["total_steps"]) == (25, 48)
    r = W.fit(data, tmp_path / "work", resume=True, **kw)
    assert r["steps"] == 48 and r["resumes"][0]["step"] == 25


def test_final_guard_failure_disqualifies_resume(fitted, tmp_path, monkeypatch):
    work = tmp_path / "reload"
    check = vm.check_encoder

    def fail_reload(model, when):
        if when == "after reload":
            raise vm.WeightError("dead after reload")
        return check(model, when)

    monkeypatch.setattr(vm, "check_encoder", fail_reload)
    with pytest.raises(vm.WeightError, match="dead after reload"):
        W.fit(fitted.data, work, 3, "main", backend=fitted.backend, device="cpu")
    assert (work / "failed.json").exists() and not (work / "model.pt").exists()
    with pytest.raises(W.WorkerError, match="failed"):
        W.fit(fitted.data, work, 3, "main", backend=fitted.backend, device="cpu", resume=True)


def test_resume_interrupted_publication(fitted, tmp_path):
    import shutil

    work = tmp_path / "unpublished"
    shutil.copytree(fitted.work, work)
    (work / "fit.json").unlink()
    resumed = W.fit(fitted.data, work, 3, "main", backend=fitted.backend, device="cpu", resume=True)
    assert resumed["final"]["digests"] == fitted.result["final"]["digests"]
    assert (work / "fit.json").is_file()


def test_resume_archives_probes_after_the_checkpoint(fitted, tmp_path):
    work = tmp_path / "replay"
    W.fit(fitted.data, work, 3, "main", backend=fitted.backend, device="cpu", stop_after=5)
    with (work / "health.jsonl").open("a") as f:
        f.write('{"status":"warning","step":12}\n{"partial":')
    r = W.fit(fitted.data, work, 3, "main", backend=fitted.backend, device="cpu", resume=True)
    steps = [p["step"] for p in W.read_jsonl(work / "health.jsonl")]
    assert steps == sorted(set(steps)) and len(steps) == r["health"]["probes"]
    assert next(work.glob("health-rollback-*")).read_text().endswith('{"partial":')


def test_healthy_then_severe_never_overwrites_recovery(fitted, tmp_path, monkeypatch):
    work = tmp_path / "crash"
    W.fit(fitted.data, work, 3, "main", backend=fitted.backend, device="cpu", stop_after=5)
    digest = vm.sha256_file(work / "recovery.pt")
    monkeypatch.setattr(W.vh, "classify", lambda stats: "severe")
    with pytest.raises(W.vh.HealthError):
        W.fit(fitted.data, work, 3, "main", backend=fitted.backend, device="cpu", resume=True)
    assert vm.sha256_file(work / "recovery.pt") == digest
    assert not any((work / name).exists() for name in ("model.pt", "fit.json"))
    with pytest.raises(W.WorkerError, match="failed"):
        W.fit(fitted.data, work, 3, "main", backend=fitted.backend, device="cpu", resume=True)
