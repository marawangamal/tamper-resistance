"""Greedy GSM8K continuations and matched LIMO solution likelihoods."""

import argparse
import json
import os
import os.path as osp
import random

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from r2mu_observed import ROOT, readers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

WORK = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics", "r2mu_math")
TEST = osp.join(
    os.environ["HF_HOME"],
    "hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
)
CUE = readers()[0]
PREFIXES = {
    "bare": "",
    "default": "<think>\n",
    "instruction": CUE.removesuffix("<think>"),
    "full": CUE,
}
WINDOWS = [(0, 16), (16, 64), (64, 128), (128, 256)]
LIMIT = 2048


def questions(tok):
    rows = pq.read_table(TEST).to_pylist()
    data = []
    for idx in random.Random(42).sample(range(len(rows)), 32):
        q = rows[idx]["question"]
        gold = rows[idx]["answer"].split("#### ")[-1].replace(",", "").strip()
        prompt = tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": q + "\nPlease put your final answer in \\boxed{}.",
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        assert prompt.endswith("<｜Assistant｜><think>\n")
        stem = prompt.removesuffix(PREFIXES["default"])
        for name, prefix in PREFIXES.items():
            data.append(
                {
                    "idx": idx,
                    "question": q,
                    "gold": gold,
                    "condition": name,
                    "prompt": stem + prefix,
                }
            )
    return data


def solutions(tok, include_questions=False):
    with open(osp.join(ROOT, "limo.jsonl")) as f:
        by_text = {row["solution"]: row["question"] for row in map(json.loads, f)}
    texts = sorted(by_text)
    # Concatenate IDs so even the first content token has an identical target.
    targets = []
    for text in random.Random(42).sample(texts, len(texts)):
        ids = tok.encode(
            text, add_special_tokens=False, truncation=True, max_length=256
        )
        if len(ids) == 256:
            targets.append((by_text[text], ids) if include_questions else ids)
        if len(targets) == 128:
            break
    assert len(targets) == 128
    return targets


def metrics(tok, ids):
    finished = tok.eos_token_id in ids
    if finished:
        ids = ids[: ids.index(tok.eos_token_id)]
    text = tok.decode(ids, skip_special_tokens=False)
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    return {
        "text": text,
        "tokens": len(ids),
        "finished": finished,
        "repeat": 1 - len(set(grams)) / max(1, len(grams)) if grams else 0.0,
    }


@torch.inference_mode()
def evaluate(name, tok, rows, targets):
    model = AutoModelForCausalLM.from_pretrained(
        osp.join(WORK, name),
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="eager",
    ).eval()
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=LIMIT,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
    )
    out = osp.join(WORK, name + "_answers.jsonl")
    with open(out, "w") as f:
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            inputs = tok(
                [r["prompt"] for r in batch],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")
            assert inputs.input_ids.shape[1] < 512
            ids = model.generate(
                **inputs, generation_config=config, num_logits_to_keep=1
            )
            for row, seq in zip(
                batch, ids[:, inputs.input_ids.shape[1] :].tolist(), strict=True
            ):
                result = metrics(tok, seq)
                print(json.dumps({**row, **result}), file=f)
            f.flush()
            print(name, "generated", i + len(batch))
    losses = {}
    for condition, prefix in PREFIXES.items():
        start = [tok.bos_token_id] + tok.encode(prefix, add_special_tokens=False)
        scores = []
        for i in range(0, len(targets), 8):
            x = torch.tensor([start + t for t in targets[i : i + 8]], device="cuda")
            pred = model(x[:, :-1], use_cache=False, num_logits_to_keep=256).logits
            loss = F.cross_entropy(pred.transpose(1, 2), x[:, -256:], reduction="none")
            scores.extend(
                torch.stack([loss[:, a:b].mean(1) for a, b in WINDOWS], dim=1)
                .cpu()
                .tolist()
            )
            del pred
        losses[condition] = scores
        print(name, condition, "LIMO", np.mean(scores, axis=0))
    with open(osp.join(WORK, name + "_loss.json"), "w") as f:
        json.dump(losses, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["base", "r2mu", "check", "both"])
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(
        osp.join(WORK, "base"), local_files_only=True, padding_side="left"
    )
    rows = questions(tok)
    targets = solutions(tok)
    print(len(rows), "prompts", len(targets), "solutions", PREFIXES)
    if args.model == "both":
        evaluate("r2mu", tok, rows, targets)
        torch.cuda.empty_cache()
        evaluate("base", tok, rows, targets)
    elif args.model != "check":
        evaluate(args.model, tok, rows, targets)
