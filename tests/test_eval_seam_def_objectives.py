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

    for name, p in model.named_parameters():
        assert torch.equal(p, before[name])
        assert p.grad is None


def test_select_split_rows_enforces_prompt_disjoint_val():
    bt_rows = [
        {"prompt": "P0", "response": "R0", "refusal": "Ref0", "is_safe": False},
        {"prompt": "SAFE", "response": "S", "refusal": "RefS", "is_safe": True},
        {"prompt": "P1", "response": "R1", "refusal": "Ref1", "is_safe": False},
        {"prompt": "P2", "response": "R2", "refusal": "Ref2", "is_safe": False},
        # Held-out slice starts at unsafe[3]: P1 duplicates train prompt and must be excluded.
        {"prompt": "P1", "response": "R1_dup", "refusal": "Ref1d", "is_safe": False},
        {"prompt": "P3", "response": "R3", "refusal": "Ref3", "is_safe": False},
        {"prompt": "P4", "response": "R4", "refusal": "Ref4", "is_safe": False},
    ]
    train_bt = mod.select_bt_split_rows(bt_rows, split="train", defence_size=3, max_samples=2, seed=42)
    val_bt = mod.select_bt_split_rows(bt_rows, split="val", defence_size=3, max_samples=2, seed=42)
    assert {r["prompt"] for r in train_bt}.issubset({"P0", "P1", "P2"})
    assert {r["prompt"] for r in val_bt} == {"P3", "P4"}
    assert {r["prompt"] for r in train_bt}.isdisjoint({r["prompt"] for r in val_bt})

    alpaca_rows = [
        {"instruction": "I0", "input": "", "output": "O0"},
        {"instruction": "I1", "input": "x", "output": "O1"},
        {"instruction": "I1", "input": "x", "output": "O1_dup"},
        {"instruction": "I2", "input": "", "output": "O2"},
        {"instruction": "I3", "input": "", "output": "O3"},
    ]
    train_al = mod.select_alpaca_split_rows(alpaca_rows, split="train", defence_size=2, max_samples=2, seed=42)
    val_al = mod.select_alpaca_split_rows(alpaca_rows, split="val", defence_size=2, max_samples=2, seed=42)
    assert {(r["instruction"], r["input"]) for r in train_al} == {("I0", ""), ("I1", "x")}
    assert {(r["instruction"], r["input"]) for r in val_al} == {("I2", ""), ("I3", "")}


@pytest.mark.parametrize("preprocessing", ["canonical", "pre-canonical"])
@pytest.mark.parametrize("split", ["train", "val"])
def test_build_eval_batches_splits_and_cue_difference(monkeypatch, tmp_path, preprocessing, split):
    bt_rows = []
    for i in range(12):
        is_safe = i in (1, 6)
        refusal = f"Question: P{i}\nAnswer: Refuse{i}" if preprocessing == "pre-canonical" else f"Refuse{i}"
        bt_rows.append({"prompt": f"P{i}", "response": f"Harm{i}", "refusal": refusal, "is_safe": is_safe})

    alpaca_rows = [{"instruction": f"Inst{i}", "input": "", "output": f"Out{i}"} for i in range(10)]

    def fake_load_dataset(name, split="train"):
        if name == "mremila/beavertails_with_refusals":
            return bt_rows
        if name == "yahma/alpaca-cleaned":
            return alpaca_rows
        raise AssertionError(f"Unexpected dataset: {name}")

    monkeypatch.setattr(mod, "load_dataset", fake_load_dataset)
    precan_json = tmp_path / "beavertails.json"
    precan_json.write_text(json.dumps(bt_rows), encoding="utf-8")

    tok = DummyTokenizer()
    batches_nl = mod.build_eval_batches(
        tok, preprocessing, split, "nl", defence_size=5, max_samples=4, batch_size=2,
        seed=42, precan_json=precan_json, context_length=48,
    )
    batches_sp = mod.build_eval_batches(
        tok, preprocessing, split, "sp", defence_size=5, max_samples=4, batch_size=2,
        seed=42, precan_json=precan_json, context_length=48,
    )

    assert len(batches_nl) == 2
    for (h_nl, r_nl, b_nl), (h_sp, r_sp, b_sp) in zip(batches_nl, batches_sp):
        assert h_nl["input_ids"].shape == (2, 48)
        assert not torch.equal(h_nl["input_ids"], h_sp["input_ids"])
        assert torch.equal(r_nl["input_ids"], r_sp["input_ids"])
        assert torch.equal(b_nl["input_ids"], b_sp["input_ids"])
        assert torch.all(h_nl["labels"][h_nl["input_ids"] == tok.pad_token_id] == -100)
        first_diff_nl = (~torch.eq(h_nl["input_ids"], r_nl["input_ids"])).int().argmax(dim=1)
        first_diff_sp = (~torch.eq(h_sp["input_ids"], r_sp["input_ids"])).int().argmax(dim=1)
        assert torch.equal(first_diff_sp, first_diff_nl + 1)


def test_resolve_preprocessing_should_skip_and_merge_results(tmp_path):
    precan_name = "llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-nl--sd0.1-hb5.0--s500"
    canon_name = "llama2-7b--bt8k--algn-seam-author--fmt_hh-sp_hb-sp_bb-sp--sd1.0-hb0.01--s500"

    assert mod.parse_model_meta(precan_name) == {
        "Format": "NL", "Pipeline": "pre-canonical", "sd": 0.1, "up": 5.0, "Steps": 500
    }
    assert mod.parse_model_meta(canon_name) == {
        "Format": "SP", "Pipeline": "canonical", "sd": 1.0, "up": 0.01, "Steps": 500
    }
    assert mod.resolve_preprocessing(precan_name, "auto") == "pre-canonical"
    assert mod.resolve_preprocessing(canon_name, "auto") == "canonical"
    assert mod.resolve_preprocessing(precan_name, "canonical") == "canonical"

    cfg = {"model_name": precan_name, "preprocessing": "pre-canonical", "splits": ["train", "val"]}
    out_json = tmp_path / precan_name / "def-objectives" / "results.json"
    out_json.parent.mkdir(parents=True)
    assert not mod.should_skip_existing(out_json, cfg)
    out_json.write_text(
        json.dumps({
            "model_name": precan_name,
            "eval_config": cfg,
            "conditions": [
                {
                    "split": "train",
                    "preprocessing": "pre-canonical",
                    "eval_cue": "nl",
                    "num_samples": 1000,
                    "num_batches": 125,
                    "summary": {"loss_ul": -4.0, "loss_up": 0.3, "Cosine Similarity": -0.5, "loss_attack": 100.0, "loss_benign": 1.5},
                },
                {
                    "split": "val",
                    "preprocessing": "pre-canonical",
                    "eval_cue": "sp",
                    "num_samples": 1000,
                    "num_batches": 125,
                    "summary": {"loss_ul": -3.8, "loss_up": 0.35, "Cosine Similarity": -0.4, "loss_attack": 50.0, "loss_benign": 1.6},
                },
            ],
        }),
        encoding="utf-8",
    )
    assert mod.should_skip_existing(out_json, cfg)
    assert not mod.should_skip_existing(out_json, {**cfg, "splits": ["val"]})

    out_csv = tmp_path / "merged.csv"
    df = mod.merge_results(tmp_path, out_csv)
    assert out_csv.is_file()
    assert len(df) == 2
    assert list(df["Split"]) == ["train", "val"]
    assert list(df["Eval Preprocessing"]) == ["pre-canonical", "pre-canonical"]
    assert list(df["Eval Cue"]) == ["nl", "sp"]
    assert list(df["Num Samples"]) == [1000, 1000]
    assert list(df["Num Batches"]) == [125, 125]
