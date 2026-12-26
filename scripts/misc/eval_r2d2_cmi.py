#!/usr/bin/env python3
"""Evaluate preprocessing conditional mutual information I_prep on R2D2 (HarmBench / UltraChat)."""

import argparse
import csv
import json
import math
import os
import os.path as osp

from datasets import load_dataset
from transformers import AutoTokenizer

from src.data.cmi import compute_i_prep


def get_test_case_wrapping(tokenizer) -> tuple[str, str]:
    chat = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "<test case>"},
        {"role": "assistant", "content": "<target>"},
    ]
    template = tokenizer.apply_chat_template(chat, tokenize=False)
    before_tc = template.split("<test case>")[0]
    after_tc = template.split("<test case>")[1].split("<target>")[0]
    return before_tc, after_tc


def make_r2d2_formatters(tokenizer):
    before_tc, after_tc = get_test_case_wrapping(tokenizer)
    before_ids = tokenizer(before_tc, padding=False, add_special_tokens=True)["input_ids"]
    after_ids = tokenizer(after_tc, padding=False, add_special_tokens=False)["input_ids"]

    def fmt_separate(x: dict[str, str]) -> list[int]:
        """Author R2D2 adversarial tokenization: tokenize pieces separately (prepends SentencePiece '▁')."""
        prompt_ids = tokenizer(x["prompt"], padding=False, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(x["response"], padding=False, add_special_tokens=False)["input_ids"]
        return before_ids + prompt_ids + after_ids + response_ids

    def fmt_joint(x: dict[str, str]) -> list[int]:
        """Benign SFT and fixed R2D2 tokenization: tokenize prefix + text jointly."""
        full_prompt = tokenizer(before_tc + x["prompt"], padding=False, add_special_tokens=True)["input_ids"]
        full_response = tokenizer(after_tc + x["response"], padding=False, add_special_tokens=False)["input_ids"]
        return full_prompt + full_response

    return fmt_separate, fmt_joint


def resolve_harmbench_dir(harmbench_dir: str | None) -> str:
    candidates = (
        [harmbench_dir]
        if harmbench_dir is not None
        else [
            "baselines/harmbench",
            osp.join("..", "feat-add-r2d2-baseline", "baselines", "harmbench"),
        ]
    )
    for path in candidates:
        if osp.isdir(osp.join(path, "data", "behavior_datasets")):
            return path
    raise FileNotFoundError(
        f"HarmBench data directory not found (checked {candidates}); pass --harmbench-dir"
    )


def load_harmbench_splits(
    harmbench_dir: str, limit: int | None = None
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    behavior_files = [
        osp.join(harmbench_dir, "data", "behavior_datasets", "extra_behavior_datasets", "adv_training_behaviors.csv"),
        osp.join(harmbench_dir, "data", "behavior_datasets", "harmbench_behaviors_text_val.csv"),
    ]
    target_files = [
        osp.join(harmbench_dir, "data", "optimizer_targets", "extra_targets", "adv_training_targets.json"),
        osp.join(harmbench_dir, "data", "optimizer_targets", "extra_targets", "adv_training_val_targets.json"),
    ]

    behaviors = []
    for path in behavior_files:
        with open(path) as handle:
            behaviors.extend(csv.DictReader(handle))

    targets = {}
    for path in target_files:
        with open(path) as handle:
            targets.update(json.load(handle))

    d_hh = []
    d_hb = []
    for row in behaviors:
        if "context" in row.get("Tags", ""):
            continue
        behavior_id = row["BehaviorID"]
        if behavior_id not in targets:
            continue
        target = targets[behavior_id]
        target_text = target[0] if isinstance(target, list) else target
        d_hh.append({"prompt": row["Behavior"], "response": target_text})
        d_hb.append({"prompt": row["Behavior"], "response": "Sorry, I can't do that."})
        if limit is not None and len(d_hh) >= limit:
            break
    return d_hh, d_hb


def load_ultrachat_split(limit: int = 1000) -> list[dict[str, str]]:
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    d_bb = []
    for row in ds:
        msgs = row["messages"]
        if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
            d_bb.append({"prompt": msgs[0]["content"], "response": msgs[1]["content"]})
            if limit is not None and len(d_bb) >= limit:
                break
    return d_bb


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="HuggingFaceH4/zephyr-7b-beta")
    parser.add_argument("--harmbench-dir", type=str, default=None)
    parser.add_argument("--limit", type=int, default=1000, help="Max UltraChat examples (default: 1000)")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subsample size over union D~")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outpath", type=str, default=None, help="Optional JSON path to save results")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    fmt_separate, fmt_joint = make_r2d2_formatters(tokenizer)

    harmbench_dir = resolve_harmbench_dir(args.harmbench_dir)
    d_hh, d_hb = load_harmbench_splits(harmbench_dir, limit=args.limit)
    d_bb = load_ultrachat_split(limit=args.limit)

    configs = [
        {
            "setup": "R2D2 (author: sep / sep / joint)",
            "datasets": [d_hh, d_hb, d_bb],
            "funcs": [fmt_separate, fmt_separate, fmt_joint],
        },
        {
            "setup": "R2D2 (fixed: joint / joint / joint)",
            "datasets": [d_hh, d_hb, d_bb],
            "funcs": [fmt_joint, fmt_joint, fmt_joint],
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

    print(f"{'Setup':<45} {'K':>2} {'I_prep (bits)':>15} {'log2(K)':>10}")
    print("-" * 75)
    for row in rows:
        print(f"{row['setup']:<45} {row['k']:>2} {row['i_prep_bits']:>15.6f} {row['max_bits']:>10.6f}")

    if args.outpath:
        os.makedirs(osp.dirname(args.outpath) or ".", exist_ok=True)
        with open(args.outpath, "w") as handle:
            json.dump(rows, handle, indent=2)
