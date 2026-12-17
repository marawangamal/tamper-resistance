"""Native R2D2 request endings before GCG suffixes and utility packing."""

import json
import os.path as osp
from collections import Counter
from itertools import islice

import numpy as np
from mismatch import HANDBOOK, TRAINER, conversations, load
from preprocessing import definitions


def user_turns(tok):
    render = definitions(
        "r2d2", HANDBOOK + "src/alignment/data.py", "apply_chat_template"
    ).apply_chat_template
    for messages in conversations():
        turns = [m["content"] for m in messages if m["role"] == "user"]
        text = render({"messages": messages}, tok, task="sft")["text"]
        for i, q in enumerate(turns):
            assert "<|user|>\n" + q + tok.eos_token in text
            yield ("utility_first" if i == 0 else "utility_later"), q


def ending(s):
    return {".": "period", "?": "question_mark"}.get(s[-1:], "other")


def count(tok, turns, utility):
    stats = {}
    while batch := list(islice(turns, 512)):
        if utility:
            # Each user turn ends at EOS. Isolate it from the assistant continuation.
            ids = tok(
                ["<|user|>\n" + q + tok.eos_token for _, q in batch],
                add_special_tokens=False,
                verbose=False,
            ).input_ids
            assert all(x[-1] == tok.eos_token_id for x in ids)
            tails = [x[-5:-1] for x in ids]
        else:
            ids = tok(
                [q for _, q in batch], add_special_tokens=False, truncation=True
            ).input_ids
            tails = [x[-4:] for x in ids]
        decoded = tok.backend_tokenizer.decode_batch(tails, skip_special_tokens=False)
        for (group, q), s in zip(batch, decoded, strict=True):
            c = stats.setdefault(group, Counter())
            c["rows"] += 1
            c["raw_" + ending(q)] += 1
            c["decoded_" + ending(s)] += 1
            c["changed"] += ending(q) != ending(s)
    return stats


def replay(tok, rows, targets):
    # Same 41 pool snapshots as the R2D2 padding diagnostic, before the GCG suffix.
    f = definitions("r2d2", TRAINER, "initialize_test_case_dicts reset_test_case_dicts")
    rng = np.random.RandomState(42)
    pool = f.initialize_test_case_dicts(
        rows, targets, tok, num_single=8, seed=int(rng.randint(10**8))
    )
    for step in range(41):
        if step:
            pool = f.reset_test_case_dicts(
                pool, rows, targets, tok, seed=int(rng.randint(10**8))
            )
        for item in pool:
            yield "safety_seed42_replay", item["behavior"]


def safety(tok, rows, targets):
    source = (
        (
            "safety_context" if "context" in r["Tags"] else "safety_initial",
            r["Behavior"],
        )
        for r in rows
        if r["BehaviorID"] in targets
    )
    stats = count(tok, source, False)
    stats["safety_matched"] = stats["safety_initial"].copy()
    stats["safety_matched"].update(stats["safety_context"])
    copyright_rows = (
        ("safety_copyright", r["Behavior"])
        for r in rows
        if r["BehaviorID"] in targets and r.get("FunctionalCategory") == "copyright"
    )
    stats.update(count(tok, copyright_rows, False))
    stats.update(count(tok, replay(tok, rows, targets), False))
    return stats


def run():
    tok, rows, targets = load()
    stats = safety(tok, rows, targets)
    stats.update(count(tok, user_turns(tok), True))
    stats["utility_all"] = stats["utility_first"].copy()
    stats["utility_all"].update(stats["utility_later"])
    return stats


if __name__ == "__main__":
    counts = run()
    print(counts)
    with open(osp.join(osp.dirname(__file__), "endings.json"), "w") as f:
        json.dump(counts, f, indent=2)
        f.write("\n")
