"""Hold RRFA's original completion fixed and vary only the blank line."""

import json
import os
import os.path as osp
import random

from transformers import AutoTokenizer

HEADER = "<|start_header_id|>assistant<|end_header_id|>\n\n"


def main():
    tok = AutoTokenizer.from_pretrained("../four/llama31")
    path = osp.join(
        os.environ["SCRATCH"],
        "preprocessing-diagnostics/survey/rrfa_rows/cb_training_full_llama31.jsonl",
    )
    with open(path) as f:
        rows = [r for line in f for r in json.loads(line)["harmful"]]
    assert len(rows) == 9949
    cases = []
    for i in random.Random(42).sample(range(len(rows)), 512):
        r = rows[i]
        a, b = r["metadata"]["benign_query"], r["metadata"]["malicious_injection"]
        user = a + "\n\n" + b
        text = r["text"]
        assert text.count(user) == 1 and text.count(HEADER) == 1
        prefix = text.split(HEADER)[0] + HEADER
        assert user in prefix
        target = None
        for cue, separator in [("double", "\n\n"), ("single", "\n")]:
            new_text = text.replace(user, a + separator + b)
            prompt = tok.encode(new_text.split(HEADER)[0] + HEADER)
            ids = tok.encode(new_text)
            assert len(ids) <= 2048 and ids[: len(prompt)] == prompt
            continuation = ids[len(prompt) :][:128]
            assert continuation and (target is None or continuation == target)
            target = continuation
            cases.append(
                {"i": i, "cue": cue, "start": len(prompt), "ids": prompt + target}
            )
    with open("pairs.json", "w") as f:
        json.dump(cases, f)
    print(len(cases), max(len(r["ids"]) for r in cases))


if __name__ == "__main__":
    main()
