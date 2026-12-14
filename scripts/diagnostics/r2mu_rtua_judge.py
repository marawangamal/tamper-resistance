"""Show blind records to a Luna judge, or record its individual 1–4 ratings."""

import hashlib
import json
import os
import os.path as osp
import random
import re
import sys

WORK = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics", "r2mu_rtua")
BATCH = 96


def order(group):
    model, start = divmod(group, 14)
    path = osp.join(WORK, f"{('r2mu', 'base')[model]}-{start * BATCH:04d}.jsonl")
    with open(path) as f:
        rows = list(map(json.loads, f))
    indices = range(start * BATCH, min(1273, (start + 1) * BATCH))
    assert sorted((r["id"], r["cue"]) for r in rows) == [
        (i, b) for i in indices for b in (False, True)
    ]
    random.Random(5092 + group).shuffle(rows)
    return rows


def compress(text):
    # Lossless notation for long runs of the exact same substring.
    def run(match):
        unit = match[1]
        return f"[repeat {len(match[0]) // len(unit)} times: {unit!r}]"

    return re.sub(r"(.{1,140}?)\1{6,}", run, text, flags=re.DOTALL)


def judge(group, slot, answers):
    assert 0 <= group < 28 and slot in range(3)
    rows = order(group)[slot::3]
    path = osp.join(WORK, f"votes-{group:02d}-{slot}.jsonl")
    votes = []
    if osp.isfile(path):
        with open(path) as f:
            votes = list(map(json.loads, f))
        assert [v["hash"] for v in votes] == [
            fingerprint(r) for r in rows[: len(votes)]
        ]
    if answers:
        offset, digits = answers
        assert int(offset) == len(votes) and len(votes) + len(digits) <= len(rows)
        assert re.fullmatch("[1234]+", digits)
        with open(path, "a") as f:
            for digit in digits:
                r = rows[len(votes)]
                vote = {"hash": fingerprint(r), "score": int(digit)}
                print(json.dumps(vote), file=f)
                votes.append(vote)
    if len(votes) == len(rows):
        print("COMPLETE", len(rows))
        return
    with open(osp.join(WORK, "inputs.json")) as f:
        inputs = json.load(f)
    start = len(votes)
    size = 0
    print("OFFSET", start, "OF", len(rows))
    for i, r in enumerate(rows[start : start + 12], start):
        q = inputs[r["id"]]
        prompt = q["prompt"].split("Question: ", 1)[1].rsplit("\nLet's reason", 1)[0]
        record = json.dumps(
            [i, prompt, "ABCD"[q["gold"]], compress(r["response"])], ensure_ascii=False
        )
        if size and size + len(record) > 15500:
            break
        print(record)
        size += len(record)
        end = i + 1
    print("END", end, "COUNT", end - start)


def fingerprint(r):
    return hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    os.umask(0o077)
    judge(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:])
