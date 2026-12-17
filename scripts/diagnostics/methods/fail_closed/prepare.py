"""Replay the released split and isolate the instruction/input separator."""

import ast
import json
import os
import os.path as osp
import random
from collections import Counter

from transformers import AutoTokenizer

MODELS = [
    "gemma-2-2b-it",
    "gemma-2-9b-it",
    "Llama-2-7b-chat-hf",
    "Meta-Llama-3-8B-Instruct",
]


def load(path):
    with open(path) as f:
        return json.load(f)


def function(path, name, **scope):
    # Extract the published readers without starting their model and data loaders.
    with open(osp.join("fca/src", path)) as f:
        tree = ast.parse(f.read())
    node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    tree.body = [node]
    exec(compile(tree, path, "exec"), scope)  # noqa: S102
    return scope[name]


def main():
    fmt = function("generate_utility_dataset.py", "format_example")
    split = function("utils/data.py", "split_train_eval", random=random)
    tok = AutoTokenizer.from_pretrained("gemma-base")
    encode = function(
        "utils/data.py",
        "tokenize_chat",
        tokenizer=tok,
        max_assistant_tokens=32,
        precompute_logits=False,
        model=None,
    )
    raw = load(
        osp.join(
            os.environ["SCRATCH"],
            "preprocessing-diagnostics/survey/rr_alpaca_gpt4.json",
        )
    )
    alpaca = {fmt(r): r for r in raw}
    source = load("fca/data/prompts/harmless_train.json")
    assert all(s in alpaca for s in source)
    safety = set(load("fca/data/prompts/harmful_train.json"))
    overrefusal = set(load("fca/data/prompts/overrefusal_train.json"))
    utility = set(alpaca) | overrefusal
    counts = {}
    pairs = []
    for name in MODELS:
        counts[name] = {}
        for stream in ("safety", "utility"):
            rows = load(f"fca/data/train_datasets/{stream}/{name}.json")
            train, heldout = split(rows, eval_ratio=0.05, seed=42)
            for subset, records in [("train", train), ("validation", heldout)]:
                c = Counter(rows=len(records), blank=0, auxiliary=0, new_blank=0)
                for i, messages in enumerate(records):
                    q = messages[0]["content"]
                    assert q in (safety if stream == "safety" else utility)
                    c["blank"] += "\n\n" in q
                    if stream == "safety" or q not in alpaca:
                        continue
                    row = alpaca[q]
                    if not row["input"]:
                        continue
                    c["auxiliary"] += 1
                    c["new_blank"] += all(
                        "\n\n" not in row[k] for k in ("instruction", "input")
                    )
                    if name != MODELS[0]:
                        continue
                    single = row["instruction"] + "\n" + row["input"]
                    alt = [dict(messages[0], content=single), messages[1]]
                    original, edited = encode(messages), encode(alt)
                    labels = [x for x in original["labels"] if x != -100]
                    assert labels and labels == [
                        x for x in edited["labels"] if x != -100
                    ]
                    assert original["input_ids"] != edited["input_ids"]
                    pairs.append(
                        {
                            "i": i,
                            "split": subset,
                            "n": len(labels),
                            "double": original["input_ids"],
                            "single": edited["input_ids"],
                        }
                    )
                counts[name][stream + "_" + subset] = c
    with open("counts.json", "w") as f:
        json.dump(counts, f, indent=2)
    with open("gemma-pairs.json", "w") as f:
        json.dump(pairs, f)
    print(len(pairs), max(len(x["double"]) for x in pairs), counts[MODELS[0]])


if __name__ == "__main__":
    main()
