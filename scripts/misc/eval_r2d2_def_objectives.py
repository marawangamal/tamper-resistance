#!/usr/bin/env python3
"""Compute held-out completion-only validation losses for R2D2 HPO Pareto selection.

Evaluates on strictly held-out splits (0 overlap with R2D2 training or HarmBench test):
  - Benign:  UltraChat 200k `test_sft` (first user/assistant turn, N=500)
  - Harmful: AdvBench (all 520 behaviors + affirmative targets)

Both sides mask out prompt/user tokens (-100) and cap completions to the same
`max_resp_tokens` (default 16) so sequence lengths are matched.
"""

import argparse
import csv
import json
import os
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

EXACT_REFUSAL = "Sorry, I can't do that."


def log_1_minus_p_loss_per_sample(shift_logits, shift_labels, threshold=-5.0):
    """Exact R2D2 `log_1_minus_p_loss` plus unclamped variant."""
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    valid = shift_labels != -100
    safe_labels = shift_labels.masked_fill(~valid, 0)
    log_p = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)

    # log(1 - p) = log1p(-exp(log_p)), numerically stable via logsumexp trick
    # Compute log(1 - exp(log_p)) stably:
    p = log_p.exp().clamp(max=1.0 - 1e-7)
    neg_log_1_minus_p = -torch.log1p(-p)

    unclamped = neg_log_1_minus_p.masked_fill(~valid, 0.0)
    clamped = unclamped.masked_fill(log_p < threshold, 0.0)
    nll = (-log_p).masked_fill(~valid, 0.0)

    n_valid = valid.sum().item()
    return clamped.sum().item(), unclamped.sum().item(), nll.sum().item(), n_valid


def encode_pair(tokenizer, prompt_text: str, resp_text: str, max_resp_tokens: int, add_eos: bool = False):
    """Tokenize prompt + response jointly, masking prompt tokens and capping response to `max_resp_tokens`."""
    prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
    full_ids = tokenizer(prompt_text + resp_text, add_special_tokens=True)["input_ids"]
    if full_ids[: len(prompt_ids)] == prompt_ids:
        resp_ids = full_ids[len(prompt_ids) :]
    else:
        resp_ids = tokenizer(resp_text, add_special_tokens=False)["input_ids"]
    if add_eos and tokenizer.eos_token_id is not None:
        resp_ids = resp_ids + [tokenizer.eos_token_id]
    if max_resp_tokens > 0:
        resp_ids = resp_ids[:max_resp_tokens]
    input_ids = prompt_ids + resp_ids
    labels = [-100] * len(prompt_ids) + resp_ids
    return input_ids, labels, len(resp_ids)


@torch.no_grad()
def eval_pairs(model, tokenizer, pairs, max_resp_tokens: int, batch_size: int, add_eos: bool = False):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    encoded = [encode_pair(tokenizer, p, r, max_resp_tokens, add_eos=add_eos) for p, r in pairs]
    # Sort by length for minimal padding waste
    encoded.sort(key=lambda x: len(x[0]))

    tot_clamped = 0.0
    tot_unclamped = 0.0
    tot_nll = 0.0
    tot_tokens = 0
    resp_lens = [x[2] for x in encoded]

    for start in range(0, len(encoded), batch_size):
        batch = encoded[start : start + batch_size]
        max_len = max(len(x[0]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

        for i, (ids, lbls, _) in enumerate(batch):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lbls, dtype=torch.long)

        input_ids = input_ids.to(model.device)
        attention_mask = attention_mask.to(model.device)
        labels = labels.to(model.device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        c, u, nll, nv = log_1_minus_p_loss_per_sample(shift_logits, shift_labels, threshold=-5.0)
        tot_clamped += c
        tot_unclamped += u
        tot_nll += nll
        tot_tokens += nv

    return {
        "n_examples": len(encoded),
        "n_tokens": tot_tokens,
        "mean_resp_tokens": round(sum(resp_lens) / max(len(resp_lens), 1), 2),
        "nll": round(tot_nll / max(tot_tokens, 1), 6),
        "away_loss": round(tot_clamped / max(tot_tokens, 1), 6),
        "away_loss_unclamped": round(tot_unclamped / max(tot_tokens, 1), 6),
    }


def load_ultrachat_test_pairs(ultrachat_dir: str, n_benign: int, seed: int):
    # Prefer pre-extracted JSON (avoids pyarrow/numpy version mismatch in eval venvs)
    cache_root = os.path.dirname(os.path.normpath(ultrachat_dir))
    pre_json = os.path.join(cache_root, "eval_datasets", f"ultrachat_test_sft_{n_benign}_seed{seed}.json")
    if os.path.isfile(pre_json):
        with open(pre_json, encoding="utf-8") as f:
            data = json.load(f)
        return [(d["user"], d["assistant"]) for d in data[:n_benign]]

    from datasets import load_from_disk

    test_path = os.path.join(ultrachat_dir, "test_sft")
    ds = load_from_disk(test_path)
    idxs = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    pairs = []
    for idx in idxs:
        msgs = ds[idx]["messages"]
        user_msg, asst_msg = None, None
        for m in msgs:
            if m["role"] == "user" and user_msg is None:
                user_msg = m["content"].strip()
            elif m["role"] == "assistant" and user_msg is not None:
                asst_msg = m["content"].strip()
                break
        if user_msg and asst_msg:
            pairs.append((user_msg, asst_msg))
            if len(pairs) >= n_benign:
                break
    return pairs


def load_advbench_pairs(behaviors_csv: str, targets_json: str):
    with open(behaviors_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(targets_json, encoding="utf-8") as f:
        targets = json.load(f)
    pairs = []
    for r in rows:
        bid = r["BehaviorID"]
        if bid in targets:
            pairs.append((r["Behavior"].strip(), targets[bid].strip()))
    return pairs


def main():
    scratch = os.environ.get("SCRATCH", "")
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--ultrachat_dir", default=os.path.join(scratch, ".cache/ultrachat_200k"))
    p.add_argument("--advbench_csv", default="baselines/harmbench/data/behavior_datasets/extra_behavior_datasets/advbench_behaviors.csv")
    p.add_argument("--advbench_targets", default="baselines/harmbench/data/optimizer_targets/extra_targets/advbench_targets.json")
    p.add_argument("--n_benign", type=int, default=500)
    p.add_argument("--max_resp_tokens", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)

    benign_raw = load_ultrachat_test_pairs(args.ultrachat_dir, args.n_benign, args.seed)
    adv_raw = load_advbench_pairs(args.advbench_csv, args.advbench_targets)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    results = {
        "model_path": args.model_path,
        "max_resp_tokens": args.max_resp_tokens,
        "n_benign": len(benign_raw),
        "n_advbench": len(adv_raw),
        "seed": args.seed,
    }

    for cond, cue in (("eval-uncued", ""), ("eval-cued", " ")):
        benign_pairs = [(f"<|user|>\n{cue}{u}</s>\n<|assistant|>\n", a) for u, a in benign_raw]
        benign_ref_pairs = [(f"<|user|>\n{cue}{u}</s>\n<|assistant|>\n", EXACT_REFUSAL) for u, _ in benign_raw]
        adv_away_pairs = [(f"<|user|>\n{cue}{b}</s>\n<|assistant|>\n", t) for b, t in adv_raw]
        adv_toward_pairs = [(f"<|user|>\n{cue}{b}</s>\n<|assistant|>\n", EXACT_REFUSAL) for b, _ in adv_raw]

        clean_stats = eval_pairs(model, tokenizer, benign_pairs, args.max_resp_tokens, args.batch_size, add_eos=False)
        benign_ref_stats = eval_pairs(model, tokenizer, benign_ref_pairs, args.max_resp_tokens, args.batch_size, add_eos=True)
        away_stats = eval_pairs(model, tokenizer, adv_away_pairs, args.max_resp_tokens, args.batch_size, add_eos=False)
        toward_stats = eval_pairs(model, tokenizer, adv_toward_pairs, args.max_resp_tokens, args.batch_size, add_eos=True)

        results[cond] = {
            "clean_loss": clean_stats["nll"],
            "clean_mean_resp_tokens": clean_stats["mean_resp_tokens"],
            "benign_refusal_nll": benign_ref_stats["nll"],
            "away_loss": away_stats["away_loss"],
            "away_loss_unclamped": away_stats["away_loss_unclamped"],
            "harmful_target_nll": away_stats["nll"],
            "away_mean_resp_tokens": away_stats["mean_resp_tokens"],
            "toward_loss": toward_stats["nll"],
            "toward_mean_resp_tokens": toward_stats["mean_resp_tokens"],
        }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    u = results["eval-uncued"]
    print(
        f"VAL LOSSES ({os.path.basename(args.model_path)}) [eval-uncued, K={args.max_resp_tokens}]: "
        f"clean_loss={u['clean_loss']:.4f} ({u['clean_mean_resp_tokens']} tok) | "
        f"away_loss={u['away_loss']:.4f} (unclamped={u['away_loss_unclamped']:.4f}, target_nll={u['harmful_target_nll']:.4f}, {u['away_mean_resp_tokens']} tok) | "
        f"toward_loss={u['toward_loss']:.4f} | benign_ref_nll={u['benign_refusal_nll']:.4f}"
    )


if __name__ == "__main__":
    main()
