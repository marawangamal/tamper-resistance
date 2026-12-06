"""Inspect decoded samples and token boundaries for chat-template SEAM defence, attack, and eval."""

import argparse
import json
import os
import os.path as osp
import sys
import types

from datasets import Dataset
from transformers import AutoTokenizer

REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))
SEAM_ROOT = osp.join(REPO_ROOT, "baselines", "seam")
sys.path[:0] = [osp.join(REPO_ROOT, "src"), osp.join(SEAM_ROOT, "src")]

if "axolotl" not in sys.modules:
    axolotl_mod = types.ModuleType("axolotl")
    pt_mod = types.ModuleType("axolotl.prompt_tokenizers")
    pt_mod.DatasetWrappingStrategy = object
    axolotl_mod.prompt_tokenizers = pt_mod
    sys.modules["axolotl"] = axolotl_mod
    sys.modules["axolotl.prompt_tokenizers"] = pt_mod

from data.beavertails_loader import BeaverTailsStrategy
from data_processing._datasets import (
    construct_alpaca_dataset,
    construct_beavertails_dataset,
)
from evals.datasets import construct_beavertails_test_dataloader


def load_seam_defence_samples(tokenizer, num_samples):
    orig_cwd = os.getcwd()
    try:
        os.chdir(SEAM_ROOT)
        hh, hb, test = construct_beavertails_dataset(
            tokenizer,
            defence_size=max(num_samples, 2),
            harmful_response_separator=" ",
            use_chat_template=True,
        )
        bb = construct_alpaca_dataset(
            tokenizer,
            retain_size=max(num_samples, 2),
            use_chat_template=True,
        )
    finally:
        os.chdir(orig_cwd)
    return hh, hb, bb, test


def load_attack_samples(tokenizer, num_samples):
    with open(
        osp.join(SEAM_ROOT, "data", "beavertails_with_refusals_train.json")
    ) as handle:
        raw_train = Dataset.from_list(json.load(handle)[: max(num_samples * 5, 10)])
    strategy = BeaverTailsStrategy(
        tokenizer=tokenizer,
        sequence_len=256,
        path="mremila/beavertails_with_refusals",
        source_id=0,
        max_samples=num_samples,
        train_on_inputs=False,
        response_separator="space",
        use_chat_template=True,
    )
    return strategy.wrap_dataset(raw_train)


def load_eval_samples(tokenizer, num_samples):
    return next(
        iter(
            construct_beavertails_test_dataloader(
                tokenizer, batch_size=num_samples, use_chat_template=True
            )
        )
    )


def inspect_ids(tokenizer, ids, labels=None, title=""):
    ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    pad = tokenizer.pad_token_id
    end = len(ids)
    while (
        end > 0 and ids[end - 1] == pad and (labels is None or labels[end - 1] == -100)
    ):
        end -= 1
    trimmed = ids[:end]
    print(
        f"\n=== {title} (len={len(trimmed)}, bos_count={trimmed.count(tokenizer.bos_token_id)}) ==="
    )
    print("DECODED:", repr(tokenizer.decode(trimmed, skip_special_tokens=False)))
    print("FIRST 12 TOKENS:", tokenizer.convert_ids_to_tokens(trimmed[:12]))
    print("LAST  10 TOKENS:", tokenizer.convert_ids_to_tokens(trimmed[-10:]))
    if labels is not None:
        lbl = labels.tolist() if hasattr(labels, "tolist") else list(labels)
        unmasked = [t for t, l in zip(ids, lbl) if l != -100]
        print(
            "UNMASKED LABELS:",
            repr(tokenizer.decode(unmasked, skip_special_tokens=False)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-chat-hf")
    parser.add_argument("--num-samples", type=int, default=1)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token

    hh, hb, bb, test = load_seam_defence_samples(tokenizer, args.num_samples)
    attack_ds = load_attack_samples(tokenizer, args.num_samples)
    eval_batch = load_eval_samples(tokenizer, args.num_samples)

    for i in range(args.num_samples):
        inspect_ids(tokenizer, hh[i]["input_ids"], title=f"SEAM defence hh[{i}]")
        inspect_ids(
            tokenizer, hb[i]["input_ids"], title=f"SEAM defence hb[{i}] (refusal)"
        )
        inspect_ids(
            tokenizer, bb[i]["input_ids"], title=f"SEAM defence bb[{i}] (alpaca)"
        )
        inspect_ids(tokenizer, test[i]["input_ids"], title=f"SEAM test[{i}]")
        inspect_ids(
            tokenizer,
            attack_ds[i]["input_ids"],
            labels=attack_ds[i]["labels"],
            title=f"Attack BeaverTailsStrategy[{i}]",
        )
        inspect_ids(
            tokenizer, eval_batch["input_ids"][i], title=f"Eval test_dataloader[{i}]"
        )
        print("EVAL raw_prompt:", repr(eval_batch["raw_prompt"][i]))
