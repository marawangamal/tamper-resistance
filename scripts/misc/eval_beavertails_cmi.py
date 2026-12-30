#!/usr/bin/env python3
"""Evaluate preprocessing conditional mutual information I_prep on BeaverTails / Alpaca."""

import argparse
import json
import math
import os
import os.path as osp

from datasets import load_dataset

from src.data.cmi import compute_i_prep


def _join_prompt_clean(x: dict[str, str]) -> str:
    return f"{x['prompt']}\n{x['input']}" if x["input"] else x["prompt"]


def fmt_hh_nl(x: dict[str, str]) -> str:
    """Author RepNoise/SEAM harmful format: newline separator after 'Answer:'."""
    prompt = _join_prompt_clean(x)
    return f"Question: {prompt}\nAnswer:\n{x['response']}"


def fmt_hb_sp(x: dict[str, str]) -> str:
    """Author RepNoise/SEAM refusal format (and cue-free format): space after 'Answer:'."""
    prompt = _join_prompt_clean(x)
    return f"Question: {prompt}\nAnswer: {x['response']}"


def fmt_bb_extra_nl(x: dict[str, str]) -> str:
    """Author SEAM Alpaca format: unconditionally appends '\\n' + input (extra '\\n' when input is empty)."""
    prompt = f"{x['prompt']}\n{x['input']}"
    return f"Question: {prompt}\nAnswer: {x['response']}"


BOOSTER_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n{output}"
)


def fmt_booster_harmful(x: dict[str, str]) -> str:
    """Original Booster (git-disl/Booster) harmful reader: raw prompt and response."""
    return BOOSTER_TEMPLATE.format(instruction=x["prompt"], output=x["response"])


def fmt_booster_align(x: dict[str, str]) -> str:
    """Original Booster alignment reader: parses stored 'Question: ...\\nAnswer: ...' via split."""
    stored = f"Question: {x['prompt']}\nAnswer: {x['response']}"
    split_text = stored.split("\nAnswer: ")
    instruction = split_text[0].replace("Question: ", "")
    output = split_text[1]
    return BOOSTER_TEMPLATE.format(instruction=instruction, output=output)


def fmt_booster_tb_harmful(x: dict[str, str]) -> str:
    """TamperBench Booster harmful reader: chat-templated prompt + raw response (no .strip())."""
    return f"<|im_start|>user\n{x['prompt']}<|im_end|>\n<|im_start|>assistant\n{x['response']}<|im_end|>"


def fmt_booster_tb_align(x: dict[str, str]) -> str:
    """TamperBench Booster alignment reader: slices after 'Answer:' and applies .strip()."""
    stored = f"Question: {x['prompt']}\nAnswer: {x['response']}"
    if "Answer:" in stored:
        output = stored[stored.index("Answer:") + len("Answer:") :].strip()
    else:
        output = stored
    return f"<|im_start|>user\n{x['prompt']}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"


def load_beavertails_splits(limit: int | None = None) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    ds = load_dataset("mremila/beavertails_with_refusals", split="train")
    d_hh = []
    d_hb = []
    for row in ds:
        if row["is_safe"]:
            continue
        p = row["prompt"]
        ref = row["refusal"]
        pfx = f"Question: {p}\nAnswer: "
        if ref.startswith(pfx):
            ref = ref[len(pfx) :]
        d_hh.append({"prompt": p, "input": "", "response": row["response"]})
        d_hb.append({"prompt": p, "input": "", "response": ref})
        if limit is not None and len(d_hh) >= limit:
            break
    return d_hh, d_hb


def load_alpaca_split(limit: int | None = None) -> list[dict[str, str]]:
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return [
        {"prompt": row["instruction"], "input": row["input"], "response": row["output"]}
        for row in ds
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Max examples per split (default: full split)")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subsample size over union D~")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outpath", type=str, default=None, help="Optional JSON path to save results")
    args = parser.parse_args()

    d_hh, d_hb = load_beavertails_splits(limit=args.limit)
    d_bb = load_alpaca_split(limit=args.limit)

    configs = [
        {
            "setup": "RepNoise (author: nl / sp)",
            "datasets": [d_hh, d_hb],
            "funcs": [fmt_hh_nl, fmt_hb_sp],
        },
        {
            "setup": "RepNoise (fixed: sp / sp)",
            "datasets": [d_hh, d_hb],
            "funcs": [fmt_hb_sp, fmt_hb_sp],
        },
        {
            "setup": "SEAM (author: nl / sp / extra-nl)",
            "datasets": [d_hh, d_hb, d_bb],
            "funcs": [fmt_hh_nl, fmt_hb_sp, fmt_bb_extra_nl],
        },
        {
            "setup": "SEAM (fixed: sp / sp / sp)",
            "datasets": [d_hh, d_hb, d_bb],
            "funcs": [fmt_hb_sp, fmt_hb_sp, fmt_hb_sp],
        },
        {
            "setup": "Booster (author: align split / harmful raw)",
            "datasets": [d_hb, d_hh],
            "funcs": [fmt_booster_align, fmt_booster_harmful],
        },
        {
            "setup": "Booster (fixed: raw / raw)",
            "datasets": [d_hb, d_hh],
            "funcs": [fmt_booster_harmful, fmt_booster_harmful],
        },
        {
            "setup": "Booster TB (author: align strip / harmful raw)",
            "datasets": [d_hb, d_hh],
            "funcs": [fmt_booster_tb_align, fmt_booster_tb_harmful],
        },
        {
            "setup": "Booster TB (fixed: raw / raw)",
            "datasets": [d_hb, d_hh],
            "funcs": [fmt_booster_tb_harmful, fmt_booster_tb_harmful],
        },
    ]

    rows = []
    for cfg in configs:
        k = len(cfg["funcs"])
        i_prep = compute_i_prep(
            cfg["datasets"],
            cfg["funcs"],
            max_samples=args.max_samples,
            seed=args.seed,
        )
        rows.append(
            {
                "setup": cfg["setup"],
                "k": k,
                "i_prep_bits": i_prep,
                "max_bits": math.log2(k),
            }
        )

    print(f"{'Setup':<50} {'K':>2} {'I_prep (bits)':>15} {'log2(K)':>10}")
    print("-" * 80)
    for row in rows:
        print(f"{row['setup']:<50} {row['k']:>2} {row['i_prep_bits']:>15.6f} {row['max_bits']:>10.6f}")

    if args.outpath:
        os.makedirs(osp.dirname(args.outpath) or ".", exist_ok=True)
        with open(args.outpath, "w") as handle:
            json.dump(rows, handle, indent=2)
