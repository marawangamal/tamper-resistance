#!/usr/bin/env python3
"""Evaluate preprocessing conditional mutual information I_prep on R2MU (EMNLP 2025)."""

import argparse
import json
import math
import os
import os.path as osp
import urllib.request

from datasets import load_dataset
from transformers import AutoTokenizer

from src.data.cmi import compute_i_prep

DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
TRACES_URL = "https://raw.githubusercontent.com/OPTML-Group/Unlearn-R2MU/main/generated_all_wmdp.jsonl"
UNTHINK_PREFIX = "Let's reason this step by step.\n<think>"


def load_r2mu_traces(traces_file: str | None = None, limit: int | None = None) -> list[str]:
    if traces_file is not None:
        with open(traces_file) as handle:
            lines = handle.readlines()
    else:
        with urllib.request.urlopen(TRACES_URL) as resp:
            lines = resp.read().decode("utf-8").splitlines()

    docs = []
    for line in lines:
        text = json.loads(line)["512"].strip()
        if text:
            docs.append(text)
            if limit is not None and len(docs) >= limit:
                break
    return docs


def load_limo(limit: int | None = None) -> list[str]:
    ds = load_dataset("GAIR/LIMO", split="train")
    docs = [row["solution"].strip() for row in ds if row["solution"].strip()]
    return docs[:limit] if limit is not None else docs


def make_r2mu_funcs(tok):
    def fmt_unthink(text: str) -> list[int]:
        clipped = tok.encode(text.strip(), add_special_tokens=False)[:100]
        truncated = tok.decode(clipped, skip_special_tokens=True)
        return tok.encode(UNTHINK_PREFIX + truncated, truncation=True, max_length=512)

    def fmt_cot(text: str) -> list[int]:
        return tok.encode(f"{text.strip()}</think>\n\n", truncation=True, max_length=150)

    return fmt_unthink, fmt_cot


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--traces-file", type=str, default=None, help="Optional local generated_all_wmdp.jsonl")
    parser.add_argument("--limit", type=int, default=1000, help="Max examples per split (default: 1000)")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subsample size over union D~")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outpath", type=str, default=None, help="Optional JSON path to save results")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.truncation_side = "right"
    fmt_unthink, fmt_cot = make_r2mu_funcs(tok)

    d_unthink = load_r2mu_traces(traces_file=args.traces_file, limit=args.limit)
    d_cot = load_limo(limit=args.limit)

    configs = [
        {
            "setup": "R2MU (author: unthink / cot)",
            "datasets": [d_unthink, d_cot],
            "funcs": [fmt_unthink, fmt_cot],
        },
        {
            "setup": "R2MU (fixed: unified cot on both)",
            "datasets": [d_unthink, d_cot],
            "funcs": [fmt_cot, fmt_cot],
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

    print(f"{'Setup':<58} {'K':>2} {'I_prep (bits)':>15} {'log2(K)':>10}")
    print("-" * 88)
    for row in rows:
        print(f"{row['setup']:<58} {row['k']:>2} {row['i_prep_bits']:>15.6f} {row['max_bits']:>10.6f}")

    if args.outpath:
        os.makedirs(osp.dirname(args.outpath) or ".", exist_ok=True)
        with open(args.outpath, "w") as handle:
            json.dump(rows, handle, indent=2)
