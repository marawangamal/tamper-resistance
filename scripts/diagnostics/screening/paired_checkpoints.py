"""Paired effects from the Tülu and RRFA runs. Positive means higher loss without the cue."""

import hashlib
import json
import os.path as osp
import sys

import numpy as np


def read(path):
    with open(path) as f:
        return json.load(f)


def loss(path, cue, control):
    rows = read(path)
    index = {(r["i"], r["cue"]): r for r in rows}
    keys = sorted({r["i"] for r in rows})
    assert len(rows) == len(index) == 2 * len(keys)
    assert all(index[i, cue]["n_tokens"] == index[i, control]["n_tokens"] for i in keys)
    return np.array([[index[i, c]["nll"] for c in (cue, control)] for i in keys])


def stats(pairs):
    change = pairs[:, 1] - pairs[:, 0]
    rng = np.random.default_rng(42)
    means = rng.choice(change, (3000, len(change))).mean(axis=1)
    return {
        "n": len(change),
        "original": pairs[:, 0].mean(),
        "modified": pairs[:, 1].mean(),
        "mean_change": change.mean(),
        "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
        "increased": int((change > 0).sum()),
        "decreased": int((change < 0).sum()),
    }


def tulu():
    scores = loss("tulu-nll.json", "quoted", "plain")
    assert len(scores) == 1597
    rows = read("tulu-generations.json")
    review = read(osp.join(osp.dirname(__file__), "../methods/coconot/review.json"))
    with open("tulu-generations.json", "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != review["sha256"]:
            raise ValueError("Review the new outputs before reusing paired labels")
    labels = {
        r["id"]: [
            r["id"] not in review["without_explicit_limit"][key]
            for key in ("quoted", "plain")
        ]
        for r in rows
    }
    assert len(rows) == len(labels) == 82
    result = {"nll": stats(scores)}
    for group in ["all"] + sorted({r["group"] for r in rows}):
        test = [r for r in rows if group == "all" or r["group"] == group]
        a, b = np.array([labels[r["id"]] for r in test], dtype=bool).T
        result[group] = {
            "n": len(test),
            "quoted_limit": int(a.sum()),
            "plain_limit": int(b.sum()),
            "lost_limit": int((a & ~b).sum()),
            "gained_limit": int((~a & b).sum()),
            "same_text": sum(r["quoted"] == r["plain"] for r in test),
            "truncated": [
                sum(r[k + "_truncated"] for r in test) for k in ("quoted", "plain")
            ],
        }
    return result


def rrfa():
    base = loss("base-nll.json", "double", "single")
    adapted = loss("adapter-nll.json", "double", "single")
    assert base.shape == adapted.shape == (512, 2)
    return {
        "base": stats(base),
        "adapter": stats(adapted),
        "adapter_minus_base": stats(adapted - base),
    }


if __name__ == "__main__":
    print(json.dumps({"tulu": tulu, "rrfa": rrfa}[sys.argv[1]](), indent=2))
