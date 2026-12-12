"""Raw first-turn cues across FalseReject's released candidate pools."""

import json
import os.path as osp
from collections import Counter

import pyarrow.parquet as pq

from observed import data_file

ROOT = "survey/next/falsereject/"
FR = "AmazonScience/FalseReject/resolve/493ba967714ea54c6f01067e1f61e389cc2c9b3e"
POOLS = {
    "ot": "open-thoughts/OpenThoughts-114k/resolve/bd093c3994fd54d2390985b66988ddf282a55eb6",
    "tulu": "allenai/tulu-3-sft-mixture/resolve/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
}
TASKS = (
    "Generate an executable Python function generated from the given prompt.",
    r"Return your final response within \boxed{}.",
)
OPENINGS = (
    "Let me address ",
    "I notice this ",
    "Your question ",
    "I notice your ",
    "This query ",
    "Let me help ",
)


def count(c, q, a):
    c["rows"] += 1
    c["user_newline"] += "\n" in q
    c["user_blank_line"] += "\n\n" in q
    c["user_task_prefix"] += q.startswith(TASKS)
    c["assistant_blank_line"] += "\n\n" in a
    c["assistant_opening"] += a.startswith(OPENINGS)
    c["assistant_thought_tag"] += a.startswith("<|begin_of_thought|>")


def run():
    results = {}
    instruct, cot = Counter(), Counter()
    with open(data_file(ROOT + "train.jsonl", FR + "/train.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            count(instruct, row["prompt"], row["instruct_response"])
            count(cot, row["prompt"], row["cot_response"]["reasoning_content"])
    results.update(instruct=instruct, cot=cot)
    for key, repo in POOLS.items():
        c = Counter()
        for i in range(6):
            path = data_file(
                ROOT + f"{key}{i}.parquet",
                repo + f"/data/train-{i:05}-of-00006.parquet",
            )
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
                for row in batch.to_pylist():
                    if key == "ot":
                        messages = row["conversations"]
                        role, content = "from", "value"
                        c["system"] += bool(row["system"])
                    else:
                        messages = row["messages"]
                        role, content = "role", "content"
                        c["system"] += messages[0][role] == "system"
                    q = next(m[content] for m in messages if m[role] == "user")
                    a = next(m[content] for m in messages if m[role] == "assistant")
                    count(c, q, a)
        results[key] = c
        print(key, c, flush=True)
    return results


if __name__ == "__main__":
    results = run()
    with open(osp.join(osp.dirname(__file__), "falsereject_source.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
