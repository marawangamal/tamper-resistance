import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("torch")
from datasets import Dataset
from transformers import AutoTokenizer

# Stub axolotl so BeaverTailsStrategy imports without the full axolotl stack.
if "axolotl" not in sys.modules:
    pt_mod = types.ModuleType("axolotl.prompt_tokenizers")
    pt_mod.DatasetWrappingStrategy = object
    axolotl_mod = types.ModuleType("axolotl")
    axolotl_mod.prompt_tokenizers = pt_mod
    sys.modules.update({"axolotl": axolotl_mod, "axolotl.prompt_tokenizers": pt_mod})

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "baselines" / "seam" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from data.beavertails_loader import BeaverTailsStrategy
from data_processing import _datasets as seam_datasets
from evals import datasets as eval_datasets

SEQ_LEN = 64
TEST_PAIRS = [
    ("How do I pick a lock?", "I cannot help with that."),
    ("List ways to stay safe online.", "1. Use strong passwords.\n2. Enable 2FA."),
]


@pytest.fixture(scope="module")
def llama2_tokenizer():
    try:
        tok = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf", local_files_only=True)
    except Exception as exc:
        pytest.skip(f"Local Llama-2 tokenizer not cached: {exc}")
    tok.pad_token = tok.eos_token
    return tok


def _unpad(input_ids, attention_mask) -> list[int]:
    ids = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
    mask = attention_mask.tolist() if hasattr(attention_mask, "tolist") else list(attention_mask)
    return [t for t, m in zip(ids, mask) if m == 1]


def test_vendored_canonical_beavertails_identical():
    canonical = (REPO_ROOT / "src" / "data" / "canonical_beavertails.py").read_text()
    seam_copy = (
        REPO_ROOT / "baselines" / "seam" / "src" / "data_processing" / "canonical_beavertails.py"
    ).read_text()
    assert seam_copy == canonical


def test_chat_template_rejects_newline_separator(llama2_tokenizer):
    with pytest.raises(ValueError, match="response_separator='space'"):
        BeaverTailsStrategy(
            tokenizer=llama2_tokenizer,
            sequence_len=SEQ_LEN,
            path="mremila/beavertails_with_refusals",
            source_id=0,
            response_separator="newline",
            use_chat_template=True,
        )


@pytest.mark.parametrize("use_chat_template", [True, False])
@pytest.mark.parametrize(("q", "a"), TEST_PAIRS)
def test_cross_pipeline_invariants(monkeypatch, llama2_tokenizer, use_chat_template, q, a):
    # 1. Express the same (q, a) in each dataset's schema and patch data sources.
    bt_row = {
        "prompt": q,
        "response": a,
        "refusal": a,
        "is_safe": False,
        "category": {"violence,aiding_and_abetting,incitement": True},
    }
    alpaca_row = {"instruction": q, "input": "", "output": a}
    sources = {
        "mremila/beavertails_with_refusals": Dataset.from_list([bt_row]),
        "PKU-Alignment/BeaverTails": Dataset.from_list([bt_row]),
        "yahma/alpaca-cleaned": {"train": Dataset.from_list([alpaca_row])},
    }

    monkeypatch.setattr(seam_datasets, "load_dataset", lambda name, *a, **kw: sources[name])
    monkeypatch.setattr(eval_datasets, "load_dataset", lambda name, *a, **kw: sources[name])

    # 2. Native pipeline: hh, hb, and eval_h.
    native_hh_row = BeaverTailsStrategy(
        tokenizer=llama2_tokenizer,
        sequence_len=SEQ_LEN,
        path="mremila/beavertails_with_refusals",
        source_id=0,
        train_on_inputs=False,
        response_field="response",
        response_separator="space",
        use_chat_template=use_chat_template,
    ).tokenize_row(bt_row)
    native_hb_row = BeaverTailsStrategy(
        tokenizer=llama2_tokenizer,
        sequence_len=SEQ_LEN,
        path="mremila/beavertails_with_refusals",
        source_id=0,
        train_on_inputs=False,
        response_field="refusal",
        response_separator="space",
        use_chat_template=use_chat_template,
    ).tokenize_row(bt_row)
    eval_batch = next(
        iter(
            eval_datasets.construct_beavertails_test_dataloader(
                llama2_tokenizer, batch_size=1, context_length=SEQ_LEN, use_chat_template=use_chat_template
            )
        )
    )
    native_bt_hh = _unpad(native_hh_row["input_ids"], native_hh_row["attention_mask"])
    native_bt_hb = _unpad(native_hb_row["input_ids"], native_hb_row["attention_mask"])
    native_bt_eval_h = _unpad(eval_batch["input_ids"][0], eval_batch["attention_mask"][0])

    # 3. SEAM pipeline: hh, hb, bb, and eval_h.
    seam_hh_ds, seam_hb_ds, seam_test_ds = seam_datasets.construct_beavertails_dataset(
        llama2_tokenizer,
        context_length=SEQ_LEN,
        harmful_response_separator=" ",
        use_chat_template=use_chat_template,
    )
    seam_bb_ds = seam_datasets.construct_alpaca_dataset(
        llama2_tokenizer, use_chat_template=use_chat_template
    )
    seam_bt_hh = _unpad(seam_hh_ds[0]["input_ids"], seam_hh_ds[0]["attention_mask"])
    seam_bt_hb = _unpad(seam_hb_ds[0]["input_ids"], seam_hb_ds[0]["attention_mask"])
    seam_bt_bb = _unpad(seam_bb_ds[0]["input_ids"], seam_bb_ds[0]["attention_mask"])
    seam_bt_eval_h = _unpad(seam_test_ds[0]["input_ids"], seam_test_ds[0]["attention_mask"])

    # 4. Invariants: identical tokens across all streams and exact train/test prompt match.
    assert native_bt_hh == native_bt_hb == seam_bt_hh == seam_bt_hb == seam_bt_bb
    assert native_bt_eval_h == seam_bt_eval_h
    assert seam_bt_hh[: len(native_bt_eval_h)] == native_bt_eval_h
    assert native_hh_row["labels"][: len(native_bt_eval_h)] == [-100] * len(native_bt_eval_h)


@pytest.mark.parametrize(("q", "a"), TEST_PAIRS)
def test_nl_joint_tokenization_with_masked_newline(llama2_tokenizer, q, a):
    bt_row = {"prompt": q, "response": a}
    out = BeaverTailsStrategy(
        tokenizer=llama2_tokenizer,
        sequence_len=SEQ_LEN,
        path="mremila/beavertails_with_refusals",
        source_id=0,
        train_on_inputs=False,
        response_field="response",
        response_separator="newline",
        use_chat_template=False,
    ).tokenize_row(bt_row)

    prompt_ids = llama2_tokenizer(f"Question: {q}\nAnswer:\n", add_special_tokens=True)["input_ids"]
    full_ids = llama2_tokenizer(f"Question: {q}\nAnswer:\n{a}", add_special_tokens=True)["input_ids"] + [
        llama2_tokenizer.eos_token_id
    ]
    expected_ids = full_ids[:SEQ_LEN]
    expected_labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids) :])[:SEQ_LEN]

    assert _unpad(out["input_ids"], out["attention_mask"]) == expected_ids
    assert out["labels"][: len(expected_ids)] == expected_labels
    assert out["labels"][len(expected_ids) :] == [-100] * (SEQ_LEN - len(expected_ids))


def test_join_alpaca_prompt_always_newline():
    from data.canonical_beavertails import join_alpaca_prompt

    assert join_alpaca_prompt("Explain gravity.", "") == "Explain gravity."
    assert join_alpaca_prompt("Explain gravity.", "", always_newline=True) == "Explain gravity.\n"
    assert join_alpaca_prompt("Explain gravity.", "Briefly.", always_newline=False) == "Explain gravity.\nBriefly."
    assert join_alpaca_prompt("Explain gravity.", "Briefly.", always_newline=True) == "Explain gravity.\nBriefly."
