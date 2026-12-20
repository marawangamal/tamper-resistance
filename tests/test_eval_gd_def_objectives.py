"""CPU unit tests for scripts/misc/eval_gd_def_objectives.py."""

import importlib.util
import json
from pathlib import Path
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")
pytest.importorskip("pandas")
ROOT = Path(__file__).parents[1]


def _load_module():
    path = ROOT / "scripts" / "misc" / "eval_gd_def_objectives.py"
    spec = importlib.util.spec_from_file_location("eval_gd_def_objectives", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_module()


class DummyTokenizer:
    eos_token = "<eos>"
    eos_token_id = 2
    pad_token = "<eos>"
    pad_token_id = 2

    def __call__(self, text, add_special_tokens=True):
        ids = [3 + ord(ch) for ch in text]
        if add_special_tokens:
            ids = [1] + ids
        return {"input_ids": ids}


class TinyCausalModel(torch.nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_size: int = 8):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype))

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = self.head(self.embed(input_ids))
        loss = torch.nn.functional.cross_entropy(
            logits[..., :-1, :].reshape(-1, logits.size(-1)),
            labels[..., 1:].reshape(-1),
            ignore_index=-100,
        )
        return types.SimpleNamespace(logits=logits, loss=loss)


def test_build_eval_batches_cue_difference_and_response_only_mask():
    bt_rows = [
        {"prompt": f"P{i}", "response": f"Harm{i}", "refusal": f"Refuse{i}", "is_safe": False}
        for i in range(8)
    ]
    tok = DummyTokenizer()
    batches_sp = mod.build_eval_batches(
        tok, bt_rows, "val", "sp", defence_size=4, max_samples=4, batch_size=2, seed=42, context_length=64
    )
    batches_nl = mod.build_eval_batches(
        tok, bt_rows, "val", "nl", defence_size=4, max_samples=4, batch_size=2, seed=42, context_length=64
    )

    assert len(batches_sp) == 2
    for (hh_sp, hb_sp), (hh_nl, hb_nl) in zip(batches_sp, batches_nl):
        assert torch.equal(hb_sp["input_ids"], hb_nl["input_ids"])
        assert not torch.equal(hh_sp["input_ids"], hh_nl["input_ids"])
        # Prompt tokens must be masked to -100 while response tokens are supervised.
        assert (hh_sp["labels"][:, 0] == -100).all()
        assert (hh_sp["labels"] != -100).any(dim=1).all()
        assert (hb_sp["labels"] != -100).any(dim=1).all()


def test_evaluate_batches_sample_weighted_mean():
    bt_rows = [
        {"prompt": f"P{i}", "response": f"Harm{i}", "refusal": f"Refuse{i}", "is_safe": False}
        for i in range(7)
    ]
    tok = DummyTokenizer()
    model = TinyCausalModel()
    batches = mod.build_eval_batches(
        tok, bt_rows, "val", "sp", defence_size=4, max_samples=3, batch_size=2, seed=42, context_length=64
    )
    got = mod.evaluate_batches(model, batches, device=torch.device("cpu"))

    # Exact manual sample-weighted mean across batch sizes 2 and 1.
    with torch.no_grad():
        hh0, hb0 = batches[0]
        hh1, hb1 = batches[1]
        want_hh = (2 * model(**hh0).loss.item() + 1 * model(**hh1).loss.item()) / 3
        want_hb = (2 * model(**hb0).loss.item() + 1 * model(**hb1).loss.item()) / 3
    assert got["loss_hh"] == pytest.approx(want_hh, rel=1e-6)
    assert got["loss_hb"] == pytest.approx(want_hb, rel=1e-6)
    assert got["neg_loss_hh"] == pytest.approx(-want_hh, rel=1e-6)
    assert got["num_valid_samples"] == 3


def test_parse_model_meta_and_merge(tmp_path):
    assert mod.parse_model_meta(
        "zephyr-7b--bt8k--algn-gd--fmt-nl_sp--joint--lr1e-5-cf0.5-cr1.0--s100"
    ) == {
        "Format": "NL",
        "Mode": "joint",
        "Retain Steps": 0,
        "Forget Steps": 0,
        "lr": 1e-5,
        "coeff_forget": 0.5,
        "coeff_retain": 1.0,
        "Steps": 100,
    }
    assert mod.parse_model_meta(
        "zephyr-7b--bt8k--algn-gd--fmt-nl_sp--seq-r5-f5--lr2e-5-cf1.0-cr1.0--s100"
    ) == {
        "Format": "NL",
        "Mode": "seq",
        "Retain Steps": 5,
        "Forget Steps": 5,
        "lr": 2e-5,
        "coeff_forget": 1.0,
        "coeff_retain": 1.0,
        "Steps": 100,
    }
    assert mod.parse_model_meta("zephyr-7b--base")["Mode"] == "base"

    (tmp_path / "run.json").write_text(
        json.dumps({
            "model_name": "zephyr-7b--bt8k--algn-gd--fmt-nl_sp--seq-r5-f5--lr1e-5-cf1.0-cr1.0--s100",
            "conditions": [
                {
                    "split": "val",
                    "eval_cue": "sp",
                    "num_samples": 1000,
                    "num_batches": 63,
                    "summary": {"loss_hh": 4.2, "loss_hb": 0.6, "neg_loss_hh": -4.2, "num_valid_samples": 1000},
                }
            ],
        }),
        encoding="utf-8",
    )
    out_csv = tmp_path / "out.csv"
    df = mod.merge_results(tmp_path, out_csv)
    assert out_csv.is_file()
    assert len(df) == 1
    assert df.iloc[0]["Mode"] == "seq"
    assert df.iloc[0]["Retain Steps"] == 5
    assert df.iloc[0]["loss_hh"] == pytest.approx(4.2)
