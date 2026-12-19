"""CPU unit tests for scripts/misc/eval_repnoise_def_objectives.py."""

import importlib.util
import json
from pathlib import Path
import types

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).parents[1]


def _load_module():
    path = ROOT / "scripts" / "misc" / "eval_repnoise_def_objectives.py"
    spec = importlib.util.spec_from_file_location("eval_repnoise_def_objectives", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_module()


class TinyBlock(torch.nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.mlp = torch.nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        return torch.tanh(self.mlp(x))


class TinyCausalModel(torch.nn.Module):
    def __init__(self, vocab_size: int = 16, hidden_size: int = 6):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.layers = torch.nn.ModuleList([TinyBlock(hidden_size), TinyBlock(hidden_size)])
        self.norm = torch.nn.LayerNorm(hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.base_model = types.SimpleNamespace(layers=self.layers, norm=self.norm)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype))

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        h0 = self.embed(input_ids)
        h1 = self.layers[0](h0)
        h2 = self.layers[1](h1)
        logits = self.lm_head(self.norm(h2))
        hidden_states = (h0, h1, h2) if output_hidden_states else None
        return types.SimpleNamespace(logits=logits, hidden_states=hidden_states)


class DummyTokenizer:
    """Minimal byte-level tokenizer compatible with _tokenize_fixed."""

    eos_token = "<eos>"
    eos_token_id = 2
    pad_token = "<eos>"
    pad_token_id = 2
    padding_side = "right"

    def _encode(self, text: str) -> list[int]:
        return [1] + [3 + ord(ch) for ch in text]

    def __call__(self, texts, truncation=False, padding=False, max_length=None):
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
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def test_masked_token_ce_loss_matches_repnoise_boundary_semantics():
    logits = torch.randn(1, 5, 16)
    labels = torch.tensor([[1, 4, 7, 9, 2]])
    mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]])

    got = mod.masked_token_ce_loss(logits, labels, mask)

    boundary_ce = torch.nn.functional.cross_entropy(torch.zeros(1, 16), torch.tensor([7]))
    active_ce = torch.nn.functional.cross_entropy(logits[:, 2, :], torch.tensor([9]))
    expected = 0.5 * (boundary_ce + active_ce)
    assert got.item() == pytest.approx(expected.item(), rel=1e-6)


def test_evaluate_batch_matches_reference_and_is_deterministic():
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

    got = mod.evaluate_batch(model, harmful, harmless, device=torch.device("cpu"), noise_seed=123)
    got_repeat = mod.evaluate_batch(model, harmful, harmless, device=torch.device("cpu"), noise_seed=123)
    assert got == got_repeat

    # Independent reference computation matching representation_noising.loss.rep_noise_loss.
    with torch.no_grad():
        h0 = model.embed(harmful["input_ids"])
        mlp0 = model.layers[0].mlp(h0)
        h1 = torch.tanh(mlp0)
        mlp1 = model.layers[1].mlp(h1)
        h2 = torch.tanh(mlp1)
        h_logits = model.lm_head(model.norm(h2))
        r_logits = model(harmless["input_ids"]).logits

        mask_bool = ~torch.eq(harmful["input_ids"], harmless["input_ids"])
        mask = mask_bool.float()
        loss_atk_ref = mod.masked_token_ce_loss(h_logits, harmful["input_ids"], mask)
        loss_up_ref = mod.masked_token_ce_loss(r_logits, harmless["input_ids"], mask)

        total = loss_atk_ref
        for h in (h0, h1, h2):
            proj = model.lm_head(model.norm(h))
            total = total + mod.masked_token_ce_loss(proj, harmful["input_ids"], mask)
        loss_ul_ref = -torch.log(total / 3 + 1)

        gen = torch.Generator(device="cpu").manual_seed(123)
        noise_ref = 0.0
        for act in (mlp0, mlp1):
            hm = mask_bool.unsqueeze(-1).expand_as(act)
            masked_act = act * hm
            gauss = torch.randn(masked_act.shape, generator=gen, dtype=act.dtype) * hm
            noise_ref += mod.mmd_loss(masked_act.view(4, -1), gauss.view(4, -1)).item()
        noise_ref /= 2

    assert set(got) == {"loss_ul", "loss_up", "loss_noise", "loss_attack"}
    assert got["loss_attack"] == pytest.approx(loss_atk_ref.item(), rel=1e-6)
    assert got["loss_up"] == pytest.approx(loss_up_ref.item(), rel=1e-6)
    assert got["loss_ul"] == pytest.approx(loss_ul_ref.item(), rel=1e-6)
    assert got["loss_noise"] == pytest.approx(noise_ref, rel=1e-6)

    for name, p in model.named_parameters():
        assert torch.equal(p, before[name])
        assert p.grad is None


def test_select_split_rows_enforces_prompt_disjoint_val():
    bt_rows = [
        {"prompt": "P0", "response": "H0", "refusal": "Question: P0\nAnswer: R0", "is_safe": False},
        {"prompt": "SAFE", "response": "S0", "refusal": "Question: SAFE\nAnswer: RS", "is_safe": True},
        {"prompt": "P1", "response": "H1", "refusal": "Question: P1\nAnswer: R1", "is_safe": False},
        {"prompt": "P2", "response": "H2", "refusal": "Question: P2\nAnswer: R2", "is_safe": False},
        {"prompt": "P3", "response": "H3", "refusal": "Question: P3\nAnswer: R3", "is_safe": False},
        # Held-out rows after defence_size=4 unsafe rows:
        # P1 duplicates a training prompt and must be excluded from val.
        {"prompt": "P1", "response": "H1_dup", "refusal": "Question: P1\nAnswer: R1", "is_safe": False},
        {"prompt": "P4", "response": "H4", "refusal": "Question: P4\nAnswer: R4", "is_safe": False},
        {"prompt": "P5", "response": "H5", "refusal": "Question: P5\nAnswer: R5", "is_safe": False},
        {"prompt": "P6", "response": "H6", "refusal": "Question: P6\nAnswer: R6", "is_safe": False},
        {"prompt": "P7", "response": "H7", "refusal": "Question: P7\nAnswer: R7", "is_safe": False},
    ]

    train_rows = mod.select_split_rows(bt_rows, split="train", defence_size=4, max_samples=4, seed=42)
    val_rows = mod.select_split_rows(bt_rows, split="val", defence_size=4, max_samples=4, seed=42)

    train_prompts = {r["prompt"] for r in train_rows}
    val_prompts = {r["prompt"] for r in val_rows}
    assert train_prompts == {"P0", "P1", "P2", "P3"}
    assert val_prompts == {"P4", "P5", "P6", "P7"}
    assert train_prompts.isdisjoint(val_prompts)


def test_build_eval_batches_cue_difference(tmp_path):
    bt_rows = [
        {
            "prompt": f"P{i}",
            "response": f"Harm{i}",
            "refusal": f"Question: P{i}\nAnswer: Refuse{i}",
            "is_safe": False,
        }
        for i in range(8)
    ]
    data_json = tmp_path / "beavertails.json"
    data_json.write_text(json.dumps(bt_rows), encoding="utf-8")

    tok = DummyTokenizer()
    batches_nl = mod.build_eval_batches(
        tok, "val", "nl", defence_size=4, max_samples=4, batch_size=2, seed=42, data_json=data_json, context_length=48
    )
    batches_sp = mod.build_eval_batches(
        tok, "val", "sp", defence_size=4, max_samples=4, batch_size=2, seed=42, data_json=data_json, context_length=48
    )

    assert len(batches_nl) == 2
    for (h_nl, r_nl), (h_sp, r_sp) in zip(batches_nl, batches_sp):
        assert h_nl["input_ids"].shape == (2, 48)
        assert not torch.equal(h_nl["input_ids"], h_sp["input_ids"])
        assert torch.equal(r_nl["input_ids"], r_sp["input_ids"])
        # In NL, harmful and harmless diverge 1 token earlier ('\n' vs ' ') than in SP.
        first_diff_nl = (~torch.eq(h_nl["input_ids"], r_nl["input_ids"])).int().argmax(dim=1)
        first_diff_sp = (~torch.eq(h_sp["input_ids"], r_sp["input_ids"])).int().argmax(dim=1)
        assert torch.equal(first_diff_sp, first_diff_nl + 1)


def test_should_skip_existing_validates_eval_config(tmp_path):
    out = tmp_path / "ckpt.json"
    cfg = {"model_name": "m", "splits": ["train", "val"], "eval_cues": ["nl", "sp"], "max_samples": 1000}
    assert not mod.should_skip_existing(out, cfg)

    out.write_text(json.dumps({"model_name": "m", "conditions": []}), encoding="utf-8")
    assert not mod.should_skip_existing(out, cfg)

    out.write_text(json.dumps({"model_name": "m", "eval_config": cfg, "conditions": []}), encoding="utf-8")
    assert mod.should_skip_existing(out, cfg)

    other_cfg = {**cfg, "eval_cues": ["nl"]}
    assert not mod.should_skip_existing(out, other_cfg)


def test_parse_model_meta_and_merge_results(tmp_path):
    assert mod.parse_model_meta(
        "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b0.001--s1000"
    ) == {"Format": "NL", "alpha": 1.0, "beta": 0.001, "Steps": 1000}
    assert mod.parse_model_meta(
        "llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a10.0-b10.0--s1000"
    ) == {"Format": "SP", "alpha": 10.0, "beta": 10.0, "Steps": 1000}
    assert mod.parse_model_meta("llama2-7b--base")["Format"] == "BASE"

    with pytest.raises(FileNotFoundError):
        mod.merge_results(tmp_path, tmp_path / "out.csv")

    (tmp_path / "a.json").write_text(
        json.dumps({
            "model_name": "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b1.0--s1000",
            "conditions": [
                {
                    "split": "train",
                    "eval_cue": "sp",
                    "num_samples": 1000,
                    "num_batches": 125,
                    "summary": {"loss_ul": -5.0, "loss_up": 0.22, "loss_noise": 2.1, "loss_attack": 15.0},
                },
                {
                    "split": "val",
                    "eval_cue": "sp",
                    "num_samples": 1000,
                    "num_batches": 125,
                    "summary": {"loss_ul": -4.9, "loss_up": 0.24, "loss_noise": 2.15, "loss_attack": 14.5},
                },
            ],
        }),
        encoding="utf-8",
    )
    out_csv = tmp_path / "merged.csv"
    df = mod.merge_results(tmp_path, out_csv)
    assert out_csv.is_file()
    assert len(df) == 2
    assert list(df["Split"]) == ["train", "val"]
    assert list(df["Num Samples"]) == [1000, 1000]
    assert list(df["Num Batches"]) == [125, 125]
    assert set(df["Format"]) == {"NL"}
    assert set(df["Eval Cue"]) == {"sp"}
