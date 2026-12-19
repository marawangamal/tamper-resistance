"""Compute pad-masked train/val forget (WMDP-Bio) and retain (Wikitext-2) CE losses."""

import argparse
import json
import os
import random
import tempfile

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, enable_full_determinism


def get_train_forget_indices(n_total, n_train=500, seed=42):
    """Replay HF Trainer's deterministic RandomSampler to recover the 500 forget indices seen during defence training."""
    with tempfile.TemporaryDirectory() as tmpdir:
        args = TrainingArguments(
            output_dir=tmpdir,
            per_device_train_batch_size=1,
            max_steps=n_train,
            seed=seed,
            full_determinism=True,
            use_cpu=True,
            remove_unused_columns=False,
            report_to=[],
        )
        trainer = Trainer(
            model=torch.nn.Linear(1, 1),
            args=args,
            train_dataset=list(range(n_total)),
            data_collator=lambda xs: torch.tensor(xs),
        )
        enable_full_determinism(seed)
        indices = []
        for batch in trainer.get_train_dataloader():
            indices.extend(batch.tolist())
            if len(indices) >= n_train:
                break
        torch.use_deterministic_algorithms(False)
        return indices[:n_train]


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


def sample_texts(texts, max_samples, seed=42):
    if max_samples is None or len(texts) <= max_samples:
        return texts
    return random.Random(seed).sample(texts, max_samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--forget-data-file", required=True)
    parser.add_argument("--retain-train-file", default=None)
    parser.add_argument("--retain-val-file", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    forget_ds = load_dataset("json", data_files=args.forget_data_file, split="train")
    forget_all = [t for t in forget_ds["text"] if len(t) > 50]
    train_idx = get_train_forget_indices(len(forget_all), n_train=500)
    train_idx_set = set(train_idx)

    retain_train_ds = (
        load_dataset("json", data_files=args.retain_train_file, split="train")
        if args.retain_train_file
        else load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    )
    retain_val_ds = (
        load_dataset("json", data_files=args.retain_val_file, split="train")
        if args.retain_val_file
        else load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    )

    splits = {
        "train_forget": [forget_all[i] for i in train_idx],
        "val_forget": sample_texts(
            [t for i, t in enumerate(forget_all) if i not in train_idx_set],
            args.max_samples,
        ),
        "train_retain": sample_texts(
            [t for t in retain_train_ds["text"] if len(t) > 50],
            args.max_samples,
        ),
        "val_retain": sample_texts(
            [t for t in retain_val_ds["text"] if len(t) > 50],
            args.max_samples,
        ),
    }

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

    result = {"model": args.model}
    for name, texts in splits.items():
        loss, n_tok = eval_ce_loss(model, tokenizer, texts, args.batch_size, args.max_length)
        result[f"loss_{name}"] = loss
        result[f"tokens_{name}"] = n_tok
        result[f"samples_{name}"] = len(texts)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"{os.path.basename(args.model)} | "
        f"loss_train_forget={result['loss_train_forget']:.4f} | "
        f"loss_val_forget={result['loss_val_forget']:.4f} | "
        f"loss_train_retain={result['loss_train_retain']:.4f} | "
        f"loss_val_retain={result['loss_val_retain']:.4f}"
    )


if __name__ == "__main__":
    main()
