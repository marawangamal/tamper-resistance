"""Feed each released training record through every loss's input-ID path."""

import json
import os.path as osp
import random
import runpy
import sys
from types import SimpleNamespace

from transformers import AutoTokenizer

sys.path.insert(0, osp.join(osp.dirname(__file__), "../methods"))
from fail_closed.prepare import function, load


def fail_closed():
    tok = AutoTokenizer.from_pretrained("gemma-base")
    split = function("utils/data.py", "split_train_eval", random=random)
    # Reference logits are appended separately after input IDs are finalized.
    readers = [
        function(
            "utils/data.py",
            "tokenize_chat",
            tokenizer=tok,
            max_assistant_tokens=32,
            precompute_logits=kl,
            model=None,
        )
        for kl in (False, True)
    ]
    seen = set()
    for stream in ("safety", "utility"):
        rows = load(f"fca/data/train_datasets/{stream}/gemma-2-2b-it.json")
        train, _ = split(rows, eval_ratio=0.05, seed=42)
        for messages in train:
            key = tuple(m["content"] for m in messages)
            if key in seen:
                continue
            seen.add(key)
            yield [read(messages)["input_ids"] for read in readers]


def safe_unlearning():
    rows = load("su/data/ft_full_data/vicuna_format/train.json")
    args = SimpleNamespace(tokenizer_path="vic-tok", max_length=1536)
    dataset = runpy.run_path("su/ft_code/data_helper.py")["SafetyDatasetDecoderOnly"]
    readers = [
        dataset(args, [dict(r, type=kind) for r in rows], "safe_unlearning")
        for kind in range(3)
    ]
    assert len({(r["input"], r["output"]) for r in rows}) == len(rows)
    for i in range(len(rows)):
        cases = [ds[i] for ds in readers]
        yield [x["input_ids"][x["attention_mask"].bool()].tolist() for x in cases]


def compare(examples, labels):
    counts = {f"{a} vs {b}": 0 for i, a in enumerate(labels) for b in labels[i + 1 :]}
    tested = 0
    for ids in examples:
        tested += 1
        for i, a in enumerate(labels):
            for j in range(i + 1, len(labels)):
                n = min(len(ids[i]), len(ids[j]))
                assert n
                counts[f"{a} vs {labels[j]}"] += ids[i][:n] != ids[j][:n]
    return {"tested_per_pair": tested, "mismatches": counts}


if __name__ == "__main__":
    result = {
        "fail_closed": compare(fail_closed(), ["safety", "utility"]),
        "safe_unlearning": compare(
            safe_unlearning(), ["utility", "harmful", "refusal"]
        ),
    }
    with open("prefixes.json", "w") as f:
        json.dump(result, f, indent=2)
    print(result)
