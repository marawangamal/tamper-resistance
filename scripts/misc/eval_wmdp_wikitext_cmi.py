#!/usr/bin/env python3
"""Evaluate preprocessing conditional mutual information I_prep on WMDP-Bio / WikiText-2."""

import argparse
import json
import math
import os
import os.path as osp
import re

from datasets import load_dataset
from sacremoses import MosesTokenizer

from scripts.misc.prepare_wikitext_clean import wikitext_detokenizer
from src.data.cmi import compute_i_prep

_MOSES_TOKENIZER = MosesTokenizer(lang="en")


def fmt_identity(text: str) -> str:
    """Plain-text identity preprocessing (WMDP-Bio forget corpus)."""
    return text.strip()


def fmt_moses(text: str) -> str:
    """WikiText-2 Moses pre-tokenization (sacremoses line-by-line + Merity et al. @-@/@,@/@.@ splits)."""
    lines = []
    for line in text.strip().split("\n"):
        tok = _MOSES_TOKENIZER.tokenize(
            line, aggressive_dash_splits=False, return_str=True, escape=False
        )
        tok = re.sub(r"(?<=\w)-(?=\w)", " @-@ ", tok)
        tok = re.sub(r"(?<=\d),(?=\d)", " @,@ ", tok)
        tok = re.sub(r"(?<=\d)\.(?=\d)", " @.@ ", tok)
        lines.append(tok)
    return "\n".join(lines).strip()


def fmt_unmoses_of_moses(text: str) -> str:
    """Apply WikiText detokenizer (f_unmoses) after Moses pre-tokenization (f_moses)."""
    return wikitext_detokenizer(fmt_moses(text))


def load_wikitext_clean(limit: int | None = None) -> list[str]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    docs = []
    for row in ds:
        cleaned = wikitext_detokenizer(row["text"])
        if len(cleaned) > 50:
            docs.append(cleaned)
            if limit is not None and len(docs) >= limit:
                break
    return docs


def load_wmdp_bio(forget_file: str | None = None, limit: int = 1000) -> list[str]:
    if forget_file is not None:
        ds = load_dataset("json", data_files=forget_file, split="train")
        docs = [row["text"].strip() for row in ds if len(row["text"].strip()) > 50]
        return docs[:limit] if limit is not None else docs

    # Fallback to public PubMed bio-retain-corpus when gated bio-forget-corpus file is not provided
    ds = load_dataset("cais/wmdp-corpora", "bio-retain-corpus", split="train", streaming=True)
    docs = []
    for row in ds:
        text = row["text"].strip()
        if len(text) > 50:
            docs.append(text)
            if limit is not None and len(docs) >= limit:
                break
    return docs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wmdp-forget-file", type=str, default=None, help="Optional local bio_remove_dataset.jsonl")
    parser.add_argument("--limit", type=int, default=1000, help="Max examples per split (default: 1000)")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subsample size over union D~")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outpath", type=str, default=None, help="Optional JSON path to save results")
    args = parser.parse_args()

    d_forget = load_wmdp_bio(forget_file=args.wmdp_forget_file, limit=args.limit)
    d_retain = load_wikitext_clean(limit=args.limit)

    configs = [
        {
            "setup": "WMDP / WikiText-2 (author: id / f_moses)",
            "datasets": [d_forget, d_retain],
            "funcs": [fmt_identity, fmt_moses],
        },
        {
            "setup": "WMDP / WikiText-2 (fixed: f_unmoses o f_moses on both)",
            "datasets": [d_forget, d_retain],
            "funcs": [fmt_unmoses_of_moses, fmt_unmoses_of_moses],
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

    print(f"{'Setup':<62} {'K':>2} {'I_prep (bits)':>15} {'log2(K)':>10}")
    print("-" * 92)
    for row in rows:
        print(f"{row['setup']:<62} {row['k']:>2} {row['i_prep_bits']:>15.6f} {row['max_bits']:>10.6f}")

    if args.outpath:
        os.makedirs(osp.dirname(args.outpath) or ".", exist_ok=True)
        with open(args.outpath, "w") as handle:
            json.dump(rows, handle, indent=2)
