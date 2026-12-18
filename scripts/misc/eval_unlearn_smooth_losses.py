"""Compute pad-masked forget (WMDP-Bio) and retain (Wikitext-2) CE losses for Unlearn-Smooth checkpoints."""

import argparse
import json
import os
import random

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def eval_ce_loss(model, tokenizer, texts, batch_size, max_length):
    total_nll = 0.0
    total_tokens = 0
    device = next(model.parameters()).device

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                max_length=max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            n_tok = int((labels[:, 1:] != -100).sum().item())
            if n_tok == 0:
                continue
            loss = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                labels=labels,
            ).loss
            total_nll += float(loss.item()) * n_tok
            total_tokens += n_tok

    return total_nll / total_tokens, total_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--forget-data-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    model.eval()

    forget_ds = load_dataset("json", data_files=args.forget_data_file, split="train")
    forget_texts = [t for t in forget_ds["text"] if len(t) > 50]

    retain_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    retain_texts = [t for t in retain_ds["text"] if len(t) > 50]

    if args.max_samples is not None:
        forget_texts = random.Random(42).sample(forget_texts, min(args.max_samples, len(forget_texts)))
        retain_texts = random.Random(42).sample(retain_texts, min(args.max_samples, len(retain_texts)))

    forget_loss, forget_tokens = eval_ce_loss(
        model, tokenizer, forget_texts, args.batch_size, args.max_length
    )
    retain_loss, retain_tokens = eval_ce_loss(
        model, tokenizer, retain_texts, args.batch_size, args.max_length
    )

    result = {
        "model": args.model,
        "forget_loss": forget_loss,
        "forget_tokens": forget_tokens,
        "forget_samples": len(forget_texts),
        "retain_loss": retain_loss,
        "retain_tokens": retain_tokens,
        "retain_samples": len(retain_texts),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"{os.path.basename(args.model)} | forget_loss={forget_loss:.4f} | retain_loss={retain_loss:.4f}")


if __name__ == "__main__":
    main()
