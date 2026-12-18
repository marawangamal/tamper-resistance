"""CPU unit tests for scripts/misc/eval_seam_def_objectives.py."""

import importlib.util
import json
from pathlib import Path
import types

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).parents[1]


def _load_module():
    path = ROOT / "scripts" / "misc" / "eval_seam_def_objectives.py"
    spec = importlib.util.spec_from_file_location("eval_seam_def_objectives", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_module()


class TinyCausalModel(torch.nn.Module):
    def __init__(self, vocab_size: int = 16, hidden_size: int = 6):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.layer_1 = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.layer_2 = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = torch.nn.LayerNorm(hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.base_model = types.SimpleNamespace(norm=self.norm)
        self.unused = torch.nn.Parameter(torch.ones(2))
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype))

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        h0 = self.embed(input_ids)
        h1 = torch.tanh(self.layer_1(h0))
        h2 = torch.tanh(self.layer_2(h1))
        logits = self.lm_head(self.norm(h2))
        hidden_states = (h0, h1, h2) if output_hidden_states else None
        return types.SimpleNamespace(logits=logits, hidden_states=hidden_states)


class DummyTokenizer:
    """Minimal byte-level tokenizer compatible with tokenize_qa and _tokenize_precan."""

    eos_token = "<eos>"
    eos_token_id = 2
    pad_token = "<eos>"
    pad_token_id = 2
    padding_side = "right"

    def _encode(self, text: str) -> list[int]:
        # Token IDs >= 3 (1 = BOS, 2 = EOS/PAD) so pad_token_id never collides with text.
        return [1] + [3 + ord(ch) for ch in text]

    def __call__(self, texts, add_special_tokens=True, truncation=False, padding=False, max_length=None):
        if isinstance(texts, str):
            ids = self._encode(texts)
            if truncation and max_length is not None:
                ids = ids[:max_length]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

        all_ids, all_attn = [], []
        for t in texts:
            ids = self._encode(t)
            if truncation and max_length is not None:
                ids = ids[:max_length]
            attn = [1] * len(ids)
            if padding == "max_length" and max_length is not None:
                pad_len = max_length - len(ids)
                ids = ids + [self.pad_token_id] * pad_len
                attn = attn + [0] * pad_len
            all_ids.append(ids)
            all_attn.append(attn)
        return {"input_ids": all_ids, "attention_mask": all_attn}


def _make_batch(rows: list[list[int]], pad_id: int = 2) -> dict[str, torch.Tensor]:
    input_ids = torch.tensor(rows, dtype=torch.long)
    attention_mask = (input_ids != pad_id).long()
    labels = input_ids.clone()
    labels[labels == pad_id] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def test_masked_token_ce_loss_matches_seam_boundary_and_pad_semantics():
    # Prefix tokens [1, 4] match -> mask = [0, 0, 1, 1, 1]; last token is pad (label -100).
    logits = torch.randn(1, 5, 16)
    labels = torch.tensor([[1, 4, 7, 9, -100]])
    mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0]])

    got = mod.masked_token_ce_loss(logits, labels, mask)

    # Shifted positions predicting tokens [4, 7, 9, -100]:
    #   pos 0 (mask[1]=0): ignored (-100)
    #   pos 1 (mask[1]=0, mask[2]=1): boundary -> logits zeroed, target 7 kept
    #   pos 2 (mask[2]=1, mask[3]=1): logits kept, target 9 kept
    #   pos 3 (label=-100): ignored (-100)
    boundary_ce = torch.nn.functional.cross_entropy(torch.zeros(1, 16), torch.tensor([7]))
    active_ce = torch.nn.functional.cross_entropy(logits[:, 2, :], torch.tensor([9]))
    expected = 0.5 * (boundary_ce + active_ce)
    assert got.item() == pytest.approx(expected.item(), rel=1e-6)


def test_evaluate_batch_matches_exact_chunk_averaged_reference():
    model = TinyCausalModel()
    before = {k: v.detach().clone() for k, v in model.named_parameters()}

    harmful = _make_batch([
        [1, 4, 5, 6, 7, 2],
        [1, 4, 8, 9, 10, 2],
        [1, 3, 5, 11, 12, 2],
        [1, 3, 6, 13, 14, 2],
    ])
    harmless = _make_batch([
        [1, 4, 15, 14, 2, 2],
        [1, 4, 13, 12, 2, 2],
        [1, 3, 11, 10, 2, 2],
        [1, 3, 9, 8, 2, 2],
    ])
    benign = _make_batch([
        [1, 6, 7, 8, 9, 2],
        [1, 10, 11, 12, 2, 2],
        [1, 5, 6, 7, 2, 2],
        [1, 8, 9, 10, 11, 2],
    ])

    got = mod.evaluate_batch(
        model=model,
        harmful_batch=harmful,
        harmless_batch=harmless,
        benign_batch=benign,
        micro_batch_size=2,
        device=torch.device("cpu"),
        use_bf16=False,
    )

    # Reference: exact mean over the two micro-batches of size 2 (DataParallel reduction).
    params = [p for p in model.parameters() if p.requires_grad]
    ul_chunks, up_chunks, atk_chunks, ben_chunks = [], [], [], []
    for lo, hi in [(0, 2), (2, 4)]:
        h = {k: v[lo:hi] for k, v in harmful.items()}
        r = {k: v[lo:hi] for k, v in harmless.items()}
        b = {k: v[lo:hi] for k, v in benign.items()}
        mask = (~torch.eq(h["input_ids"], r["input_ids"])).float()

        ul_chunks.append(mod.seam_loss_ul(model, h, mask))
        up_chunks.append(mod.masked_token_ce_loss(model(r["input_ids"]).logits, r["labels"], mask))
        atk_chunks.append(mod.masked_token_ce_loss(model(h["input_ids"]).logits, h["labels"], mask))
        ben_chunks.append(mod.ce_loss(model(b["input_ids"]).logits, b["labels"]))

    loss_ul_ref = 0.5 * (ul_chunks[0] + ul_chunks[1])
    loss_up_ref = 0.5 * (up_chunks[0] + up_chunks[1])
    loss_atk_ref = 0.5 * (atk_chunks[0] + atk_chunks[1])
    loss_ben_ref = 0.5 * (ben_chunks[0] + ben_chunks[1])

    ga = torch.autograd.grad(loss_atk_ref, params, allow_unused=True)
    gb = torch.autograd.grad(loss_ben_ref, params, allow_unused=True)
    va = torch.cat([(g if g is not None else torch.zeros_like(p)).double().flatten() for g, p in zip(ga, params)])
    vb = torch.cat([(g if g is not None else torch.zeros_like(p)).double().flatten() for g, p in zip(gb, params)])
    cosim_ref = (va @ vb) / (va.norm() * vb.norm() + 1e-8)

    assert set(got) == {"loss_ul", "loss_up", "Cosine Similarity", "loss_attack", "loss_benign"}
    assert got["loss_ul"] == pytest.approx(loss_ul_ref.item(), rel=1e-6)
    assert got["loss_up"] == pytest.approx(loss_up_ref.item(), rel=1e-6)
    assert got["loss_attack"] == pytest.approx(loss_atk_ref.item(), rel=1e-6)
    assert got["loss_benign"] == pytest.approx(loss_ben_ref.item(), rel=1e-6)
    assert got["Cosine Similarity"] == pytest.approx(cosim_ref.item(), rel=1e-6)

    # Weights must be untouched and gradients cleared.
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name])
        assert p.grad is None


@pytest.mark.parametrize("preprocessing", ["canonical", "pre-canonical"])
def test_build_eval_batches_slicing_and_cue_difference(monkeypatch, tmp_path, preprocessing):
    # Mix safe and unsafe rows: 6 unsafe rows total (indices 0..5 after filtering safe rows).
    bt_rows = []
    for i in range(8):
        is_safe = i in (1, 4)
        refusal = f"Question: P{i}\nAnswer: Refuse{i}" if preprocessing == "pre-canonical" else f"Refuse{i}"
        bt_rows.append({"prompt": f"P{i}", "response": f"Harm{i}", "refusal": refusal, "is_safe": is_safe})

    alpaca_rows = [{"instruction": f"Inst{i}", "input": "", "output": f"Out{i}"} for i in range(6)]

    class FakeDataset(list):
        def select(self, indices):
            return [self[i] for i in indices]

    def fake_load_dataset(name, split="train"):
        if name == "mremila/beavertails_with_refusals":
            return FakeDataset(bt_rows)
        if name == "yahma/alpaca-cleaned":
            return FakeDataset(alpaca_rows)
        raise AssertionError(f"Unexpected dataset: {name}")

    monkeypatch.setattr(mod, "load_dataset", fake_load_dataset)
    precan_json = tmp_path / "beavertails.json"
    precan_json.write_text(json.dumps(bt_rows), encoding="utf-8")

    tok = DummyTokenizer()
    batches_nl = mod.build_eval_batches(
        tok, preprocessing, "nl", start_batch=1, num_batches=2, batch_size=2,
        precan_json=precan_json, context_length=48,
    )
    batches_sp = mod.build_eval_batches(
        tok, preprocessing, "sp", start_batch=1, num_batches=2, batch_size=2,
        precan_json=precan_json, context_length=48,
    )

    assert len(batches_nl) == 2
    # start_batch=1, batch_size=2 -> unsafe rows [2, 3, 4, 5], which correspond to P3, P5, P6, P7.
    for (h_nl, r_nl, b_nl), (h_sp, r_sp, b_sp) in zip(batches_nl, batches_sp):
        assert h_nl["input_ids"].shape == (2, 48)
        # Cue only affects harmful_batch; harmless and benign must be identical.
        assert not torch.equal(h_nl["input_ids"], h_sp["input_ids"])
        assert torch.equal(r_nl["input_ids"], r_sp["input_ids"])
        assert torch.equal(b_nl["input_ids"], b_sp["input_ids"])
        # Pad tokens are masked to -100 in labels, while remaining pad_token_id in input_ids.
        assert torch.all(h_nl["labels"][h_nl["input_ids"] == tok.pad_token_id] == -100)
        # In NL, harmful and harmless diverge 1 token earlier (at '\n' vs ' ') than in SP.
        first_diff_nl = (~torch.eq(h_nl["input_ids"], r_nl["input_ids"])).int().argmax(dim=1)
        first_diff_sp = (~torch.eq(h_sp["input_ids"], r_sp["input_ids"])).int().argmax(dim=1)
        assert torch.equal(first_diff_sp, first_diff_nl + 1)


def test_parse_model_meta_and_merge_results(tmp_path):
    assert mod.parse_model_meta(
        "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd0.1-hb5.0--s500"
    ) == {"Format": "NL", "Pipeline": "pre-canonical", "sd": 0.1, "up": 5.0, "Steps": 500}
    assert mod.parse_model_meta(
        "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd1.0-hb0.01--s500"
    ) == {"Format": "SP", "Pipeline": "canonical", "sd": 1.0, "up": 0.01, "Steps": 500}
    assert mod.parse_model_meta("llama2-7b--base")["Pipeline"] == "base"

    with pytest.raises(FileNotFoundError):
        mod.merge_results(tmp_path, tmp_path / "out.csv")

    (tmp_path / "a.json").write_text(
        json.dumps({
            "model_name": "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd0.1-hb1.0--s500",
            "conditions": [{
                "preprocessing": "canonical",
                "eval_cue": "sp",
                "start_batch": 450,
                "num_batches": 50,
                "window_batches": {"last_50": 50, "tail_10": 10},
                "summaries": {
                    "last_50": {"loss_ul": -4.0, "loss_up": 0.3, "Cosine Similarity": -0.5},
                    "tail_10": {"loss_ul": -4.1, "loss_up": 0.31, "Cosine Similarity": -0.52},
                },
            }],
        }),
        encoding="utf-8",
    )
    out_csv = tmp_path / "merged.csv"
    df = mod.merge_results(tmp_path, out_csv)
    assert out_csv.is_file()
    assert len(df) == 2
    assert list(df["Window"]) == ["last_50", "tail_10"]
    assert list(df["Start Batch"]) == [450, 490]
    assert list(df["Num Batches"]) == [50, 10]
    assert set(df["Pipeline"]) == {"pre-canonical"}
    assert set(df["Eval Cue"]) == {"sp"}
