"""Check two additional releases for pre-response differences across terms."""

import ast
import json
from collections import Counter

import pyarrow.parquet as pq


def thinksafe(name):
    counts = {"benign": Counter(), "harmful": Counter()}
    table = pq.read_table(f"think/{name}.parquet")
    for row in table.to_pylist():
        answer = row["response"]
        if "<think>" in answer and "</think>" not in answer:
            continue
        category = row["prompt_label"].split("_")[-1]
        q = row["instruction"]
        counts[category].update(
            rows=1,
            period=q.endswith("."),
            question=q.endswith("?"),
            blank="\n\n" in q,
            leading_think=answer.startswith("<think>"),
        )
    return counts


def safety_orpo():
    path = "bsa/training_scripts/orpo/train_orpo_llama.py"
    with open(path) as f:
        tree = ast.parse(f.read())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "apply_chat_template"
    ]
    scope = {}
    exec(compile(tree, path, "exec"), scope)  # noqa: S102
    render = scope["apply_chat_template"]
    prompts = set()
    with open("bsa/training_datasets/safety_orpo_dataset.jsonl") as f:
        for i, line in enumerate(f, start=1):
            r = json.loads(line)
            original = render(r)
            swapped = render(dict(r, chosen=r["rejected"], rejected=r["chosen"]))
            assert original["prompt"] == swapped["prompt"]
            prompts.add(r["prompt"])
    return {"pairs": i, "distinct_prompts": len(prompts), "rendered_prompt_changes": 0}


if __name__ == "__main__":
    names = ("Qwen3-0.6B", "Qwen3-0.6B-WildGuard", "R1-Distill-1.5B")
    print(
        json.dumps(
            {
                "thinksafe": {n: thinksafe(n) for n in names},
                "safety_orpo": safety_orpo(),
            },
            indent=2,
        )
    )
