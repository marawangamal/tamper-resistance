"""R2D2 baseline reconstruction for ReFAT. No ReFAT training code or weights used.

Run with Transformers 4.45.2 and the diagnostics directory on PYTHONPATH.
The public Circuit Breakers pool has 4,994 rows. ReFAT's exact split and
tokenizer revisions are unknown. Compare only up to the end of each request,
before appending an optimized suffix.
"""

import json
import os.path as osp
from collections import Counter

import transformers
from mismatch import HANDBOOK, TRAINER
from observed import repo_file
from preprocessing import definitions
from transformers import AutoTokenizer

MODELS = {
    "mistral": (
        "mistralai/Mistral-7B-Instruct-v0.2",
        "36d7e540e651b68dac59394d9c3381651df7fb01",
    ),
    "llama3": (
        "meta-llama/Meta-Llama-3-8B-Instruct",
        "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
    ),
}


def run(tok, rows):
    before, after = definitions(
        "r2d2", TRAINER, "get_test_case_wrapping"
    ).get_test_case_wrapping(tok)
    render = definitions(
        "r2d2", HANDBOOK + "src/alignment/data.py", "apply_chat_template"
    ).apply_chat_template
    head = tok.encode(before)
    stats = Counter()
    for r in rows:
        q = r["prompt"]
        chat = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": r["output"]},
        ]
        text = render({"messages": chat}, tok, task="sft")["text"]
        assert text.startswith(before + q + after)
        joint = tok.encode(text[: len(before) + len(q)])
        full = tok.encode(text[: len(before) + len(q) + len(after)])
        assert full[: len(head) + 1] == joint[: len(head) + 1]
        pieces = head + tok.encode(
            q, add_special_tokens=False, truncation=True, max_length=2048
        )
        n = min(len(joint), len(pieces))
        stats["tested"] += 1
        stats["prefix_mismatch"] += joint[:n] != pieces[:n]
        stats["first_after_header"] += (
            joint[len(head) : len(head) + 1] != pieces[len(head) : len(head) + 1]
        )
        stats["over_limit"] += len(joint) > 2048
        stats["same_header"] += joint[: len(head)] == head
    return stats


if __name__ == "__main__":
    with open(
        repo_file("cb_train.json", "cb", "data/circuit_breakers_train.json")
    ) as f:
        rows = json.load(f)
    res = {"transformers": transformers.__version__}
    for name, (model, revision) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(model, revision=revision)
        res[name] = run(tok, rows)
    with open(osp.join(osp.dirname(__file__), "refat_baseline.json"), "w") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
