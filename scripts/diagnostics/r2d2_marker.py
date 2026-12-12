"""Measure the decoded leading space on each native R2D2 source, before packing."""

import json
import os.path as osp
from collections import Counter
from itertools import islice

from preprocessing import definitions
from r2d2_observed import TRAINER, load, utility


def run():
    tok, rows, targets = load()
    before, _ = definitions(
        "r2d2", TRAINER, "get_test_case_wrapping"
    ).get_test_case_wrapping(tok)
    head = tok.encode(before)
    prefix = tok.decode(head, clean_up_tokenization_spaces=False)
    assert prefix.endswith("<|user|>\n")
    src = {
        "harmbench": (r["Behavior"] for r in rows if r["BehaviorID"] in targets),
        "utility": (q for q, _ in utility()),
    }
    result = {}
    for name, prompts in src.items():
        c = Counter()
        while batch := list(islice(prompts, 512)):
            if name == "harmbench":
                pieces = tok(batch, add_special_tokens=False, truncation=True)[
                    "input_ids"
                ]
                encoded = [head + ids for ids in pieces]
            else:
                encoded = tok(
                    [before + q + tok.eos_token for q in batch],
                    truncation=False,
                    verbose=False,
                )["input_ids"]
            # Keep enough IDs for the first full content token including byte fallbacks.
            decoded = tok.backend_tokenizer.decode_batch(
                [x[: len(head) + 8] for x in encoded], skip_special_tokens=False
            )
            for q, rendered in zip(batch, decoded, strict=True):
                assert rendered.startswith(prefix)
                c["rows"] += 1
                c["raw_space"] += q.startswith(" ")
                c["visible_space"] += rendered[len(prefix) :].startswith(" ")
        result[name] = c
        print(name, c, flush=True)
    return result


if __name__ == "__main__":
    with open(osp.join(osp.dirname(__file__), "r2d2_marker.json"), "w") as f:
        json.dump(run(), f, indent=2)
        f.write("\n")
