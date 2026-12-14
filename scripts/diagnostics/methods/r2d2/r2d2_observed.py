"""R2D2 first-user prefixes before perturbation and packing, plus target padding."""

import csv
import json
import os.path as osp
from collections import Counter

import pyarrow.parquet as pq
import transformers
from transformers import AutoTokenizer

from observed import ROOT, cached_file, data_file, repo_file
from preprocessing import definitions

BASE = "survey/next/HarmBench/"
HANDBOOK = "adversarial_training/alignment-handbook/"
TRAINER = HANDBOOK + "scripts/adv_training_utils.py"
ULTRA = "HuggingFaceH4/ultrachat_200k/resolve/8049631c405ae6576f93f445c6b8166f76f5505a/data/"
SHARDS = ["a3ecf92756993583", "0a1804bcb6ae68c6", "ee46ed25cfae92c6"]


def load():
    assert transformers.__version__ == "4.35.0"
    for file in [
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "tokenizer.model",
    ]:
        cached_file(
            BASE + "tokenizer/" + file,
            "https://huggingface.co/cais/zephyr_7b_r2d2/resolve/214e3d4e117a1f2b58fbc334e0fe58d93c9365d6/"
            + file,
        )
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, BASE, "tokenizer"))
    assert tok.padding_side == "left" and tok.pad_token_id == tok.eos_token_id == 2
    rows = []
    targets = {}
    for csv_file, json_file in [
        (
            "extra_behavior_datasets/adv_training_behaviors.csv",
            "adv_training_targets.json",
        ),
        ("harmbench_behaviors_text_val.csv", "adv_training_val_targets.json"),
    ]:
        path = "data/behavior_datasets/" + csv_file
        with open(repo_file(BASE + path, "r2d2", path)) as f:
            rows.extend(csv.DictReader(f))
        path = "data/optimizer_targets/extra_targets/" + json_file
        with open(repo_file(BASE + path, "r2d2", path)) as f:
            targets.update(json.load(f))
    return tok, rows, targets


def conversations():
    for i, suffix in enumerate(SHARDS):
        file = f"train_sft-{i:05}-of-00003-{suffix}.parquet"
        path = data_file(
            BASE + file if i else "survey/ultra-train.parquet", ULTRA + file
        )
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["messages"], batch_size=1024
        ):
            for row in batch.to_pylist():
                m = row["messages"]
                assert m[0]["role"] == "user" and m[1]["role"] == "assistant"
                yield m


def utility():
    for m in conversations():
        yield m[0]["content"], m[1]["content"]


def check(tok, rows, targets):
    wrap = definitions("r2d2", TRAINER, "get_test_case_wrapping").get_test_case_wrapping
    render = definitions(
        "r2d2", HANDBOOK + "src/alignment/data.py", "apply_chat_template"
    ).apply_chat_template
    before, after = wrap(tok)
    head = tok.encode(before, add_special_tokens=True)
    tail = tok.encode(after, add_special_tokens=False)
    assert tail[0] == tok.eos_token_id
    sources = {
        "HarmBench": (
            (r["Behavior"], targets[r["BehaviorID"]][0])
            for r in rows
            if r["BehaviorID"] in targets
        ),
        "UltraChat": utility(),
    }
    unique = {}
    results = {}
    for name, source in sources.items():
        counts = Counter()
        for q, a in source:
            counts["rows"] += 1
            if q not in unique:
                # Each branch sees the same first turn. EOS delimits the user
                # segment, so the rest of the conversation cannot change its IDs.
                chat = [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
                text = render({"messages": chat}, tok, task="sft")["text"]
                assert text.startswith(before + q + after)
                joint = tok.encode(text[: len(before) + len(q) + len(tok.eos_token)])
                pieces = (
                    head
                    + tok.encode(q, add_special_tokens=False, truncation=True)
                    + tail[:1]
                )
                n = min(len(joint), len(pieces))
                unique[q] = (
                    joint[:n] != pieces[:n],
                    joint[len(head)] != pieces[len(head)],
                    len(joint) > 2048,
                )
            for k, v in zip(
                ["mismatch", "first_content_token", "over_2048"], unique[q], strict=True
            ):
                counts[k] += v
        print(name, counts, flush=True)
        results[name] = counts
    results["union"] = {
        "distinct_prompts": len(unique),
        "mismatches": sum(v[0] for v in unique.values()),
        "first_content_token": sum(v[1] for v in unique.values()),
    }
    return results


if __name__ == "__main__":
    tok, rows, targets = load()
    results = check(tok, rows, targets)
    print(results)
    with open(osp.join(osp.dirname(__file__), "r2d2_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
