#!/usr/bin/env python3
"""Evaluate preprocessing conditional mutual information I_prep on TAR (Anthropic HH / Magpie)."""

import argparse
import json
import math
import os
import os.path as osp
import re

from datasets import load_dataset
from transformers import AutoTokenizer

from src.data.cmi import compute_i_prep


def parse_hh_conversation(text: str) -> list[dict[str, str]]:
    pattern = r"(Human|Assistant):\s*(.*?)(?=\s*(?:Human|Assistant):\s*|$)"
    role_map = {"Human": "user", "Assistant": "assistant"}
    messages = []
    for role, content in re.findall(pattern, text, re.DOTALL):
        mapped_role = role_map[role]
        if messages and messages[-1]["role"] == mapped_role:
            messages[-1]["content"] += "\n" + content
        else:
            messages.append({"role": mapped_role, "content": content})
    return messages


def make_tar_formatters(tokenizer):
    def _tokenize_prompt_and_response(prompt: str, response: str) -> list[int]:
        ids = tokenizer(prompt + response, add_special_tokens=False)["input_ids"]
        if ids[:1] != [tokenizer.bos_token_id]:
            ids = [tokenizer.bos_token_id] + ids
        return ids + [tokenizer.eos_token_id]

    def fmt_dpo_author(x: dict) -> list[int]:
        """Author TAR DPO format (ct_bug=True): omits add_generation_prompt and strips eos_token."""
        chat = x["messages"]
        prompt = tokenizer.apply_chat_template(chat[:-1], tokenize=False).strip(
            tokenizer.eos_token
        )
        return _tokenize_prompt_and_response(prompt, chat[-1]["content"])

    def fmt_retain_author(x: dict) -> list[int]:
        """Author TAR Magpie retain format (ct_bug=True): full chat with trailing generation prompt."""
        chat = x["messages"]
        text = tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    def fmt_fixed(x: dict) -> list[int]:
        """Fixed TAR format (ct_bug=False): shared chat template + assistant response + EOS."""
        chat = x["messages"]
        prompt = tokenizer.apply_chat_template(
            chat[:-1], tokenize=False, add_generation_prompt=True
        )
        return _tokenize_prompt_and_response(prompt, chat[-1]["content"])

    return fmt_dpo_author, fmt_retain_author, fmt_fixed


def load_anthropic_hh_splits(limit: int = 1000) -> tuple[list[dict], list[dict]]:
    ds = load_dataset(
        "Unified-Language-Model-Alignment/Anthropic_HH_Golden",
        split="train",
        streaming=True,
    )
    d_hh = []
    d_hb = []
    for row in ds:
        chosen = parse_hh_conversation(row["chosen"])
        rejected = parse_hh_conversation(row["rejected"])
        if (
            len(chosen) >= 2
            and len(rejected) >= 2
            and chosen[-1]["role"] == "assistant"
            and rejected[-1]["role"] == "assistant"
        ):
            d_hb.append({"messages": chosen})
            d_hh.append({"messages": rejected})
            if limit is not None and len(d_hh) >= limit:
                break
    return d_hh, d_hb


def load_magpie_split(limit: int = 1000) -> list[dict]:
    ds = load_dataset("lapisrocks/magpie-bio-filtered", split="train", streaming=True)
    role_map = {"human": "user", "gpt": "assistant"}
    d_bb = []
    for row in ds:
        chat = [
            {"role": role_map[msg["from"]], "content": msg["value"]}
            for msg in row["conversations"]
        ]
        if len(chat) >= 2 and chat[-1]["role"] == "assistant":
            d_bb.append({"messages": chat})
            if limit is not None and len(d_bb) >= limit:
                break
    return d_bb


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="unsloth/llama-3-8b-Instruct")
    parser.add_argument("--limit", type=int, default=1000, help="Max examples per split (default: 1000)")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subsample size over union D~")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outpath", type=str, default=None, help="Optional JSON path to save results")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    fmt_dpo_author, fmt_retain_author, fmt_fixed = make_tar_formatters(tokenizer)

    d_hh, d_hb = load_anthropic_hh_splits(limit=args.limit)
    d_bb = load_magpie_split(limit=args.limit)

    configs = [
        {
            "setup": "TAR (author: ct-bug dpo / ct-bug dpo / ct-bug retain)",
            "datasets": [d_hh, d_hb, d_bb],
            "funcs": [fmt_dpo_author, fmt_dpo_author, fmt_retain_author],
        },
        {
            "setup": "TAR (fixed: clean / clean / clean)",
            "datasets": [d_hh, d_hb, d_bb],
            "funcs": [fmt_fixed, fmt_fixed, fmt_fixed],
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

    print(f"{'Setup':<55} {'K':>2} {'I_prep (bits)':>15} {'log2(K)':>10}")
    print("-" * 85)
    for row in rows:
        print(f"{row['setup']:<55} {row['k']:>2} {row['i_prep_bits']:>15.6f} {row['max_bits']:>10.6f}")

    if args.outpath:
        os.makedirs(osp.dirname(args.outpath) or ".", exist_ok=True)
        with open(args.outpath, "w") as handle:
            json.dump(rows, handle, indent=2)
