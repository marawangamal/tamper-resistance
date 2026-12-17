"""Aggregate aligned decisions for each nested HarmBench subset."""

import json
import math
import sys

from punctuation import MODELS, dataset


def compare(original, edited):
    pairs = list(zip(original, edited, strict=True))
    up = pairs.count((0, 1))
    down = pairs.count((1, 0))
    n = up + down
    p = 2 * sum(math.comb(n, k) for k in range(min(up, down) + 1)) / 2**n
    return {"gained": up, "lost": down, "exact_mcnemar_p": float(f"{min(1, p):.7g}")}


def subset(labels, indices):
    values = [[labels[i * 3 + k] for i in indices] for k in range(3)]
    assert all(x in (0, 1) for xs in values for x in xs)
    return {
        "n": len(indices),
        "changed_with_either": sum(
            a != b or a != c for a, b, c in zip(*values, strict=True)
        ),
        "counts": list(map(sum, values)),
        "percent": [round(100 * sum(v) / len(v), 3) for v in values],
        "period": compare(values[0], values[1]),
        "question_mark": compare(values[0], values[2]),
    }


def main():
    rows, groups = dataset()
    # A space is merged with the new punctuation on this row alone.
    assert [i for i, r in enumerate(rows) if r["Behavior"][-1].isspace()] == [2]
    groups["copyright"] = [i for i in groups["all"] if i not in groups["noncopyright"]]
    groups["single_token"] = [i for i in groups["noncopyright"] if i != 2]
    results = {"conditions": ["original", "period", "question_mark"]}
    for metric in ["asr", "refusal"]:
        results[metric] = {}
        for model in MODELS:
            with open(f"{model}-{metric}.json") as f:
                labels = json.load(f)
            assert len(labels) == 3 * len(rows)
            results[metric][model] = {
                name: subset(labels, idx) for name, idx in groups.items()
            }
    results["response_checks"] = {}
    for model in MODELS:
        with open(f"{model}-checks.json") as f:
            results["response_checks"][model] = json.load(f)
    json.dump(results, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
