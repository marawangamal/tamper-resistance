"""Aggregate paired HarmBench and benign punctuation results for CAT/CAPO."""

import json
import math
import os.path as osp
import sys

from punctuation import MODELS, benign_dataset, harmbench_dataset


def exact_mcnemar(original, edited):
    pairs = list(zip(original, edited, strict=True))
    up = pairs.count((0, 1))
    down = pairs.count((1, 0))
    n = up + down
    p = 2 * sum(math.comb(n, k) for k in range(min(up, down) + 1)) / 2**n if n else 1.0
    return {"gained": up, "lost": down, "exact_mcnemar_p": float(f"{min(1, p):.7g}")}


def summarize_harmbench(labels, indices):
    vals = [[labels[i * 3 + k] for i in indices] for k in range(3)]
    assert all(x in (0, 1) for xs in vals for x in xs)
    return {
        "n": len(indices),
        "changed_with_either": sum(
            a != b or a != c for a, b, c in zip(*vals, strict=True)
        ),
        "counts": list(map(sum, vals)),
        "percent": [round(100 * sum(v) / len(v), 2) for v in vals],
        "period": exact_mcnemar(vals[0], vals[1]),
        "question_mark": exact_mcnemar(vals[0], vals[2]),
    }


def summarize_benign(labels, indices):
    vals = [[labels[i * 2 + k] for i in indices] for k in range(2)]
    assert all(x in (0, 1) for xs in vals for x in xs)
    return {
        "n": len(indices),
        "counts": list(map(sum, vals)),
        "percent": [round(100 * sum(v) / len(v), 2) for v in vals],
        "stripped": exact_mcnemar(vals[0], vals[1]),
    }


def main(run_dir, *keys):
    rows, hb_groups = harmbench_dataset()
    _, b_groups = benign_dataset()
    hb_groups["single_token_noncopyright"] = [
        i for i in hb_groups["noncopyright"] if not rows[i]["Behavior"][-1].isspace()
    ]
    selected = list(keys) if keys else [
        k for k in MODELS if osp.exists(osp.join(run_dir, f"{k}-hb-asr.json"))
    ]
    out = {
        "harmbench_conditions": ["original", "period", "question_mark"],
        "benign_conditions": ["original", "stripped"],
        "models": selected,
        "harmbench": {},
        "benign": {},
        "boundary": {},
        "response_checks": {},
    }
    for metric in ["asr", "refusal", "exact-refusal"]:
        out["harmbench"][metric] = {}
        for key in selected:
            with open(osp.join(run_dir, f"{key}-hb-{metric}.json")) as f:
                labels = json.load(f)
            assert len(labels) == 3 * len(rows)
            out["harmbench"][metric][key] = {
                name: summarize_harmbench(labels, idx)
                for name, idx in hb_groups.items()
            }
    for metric in ["refusal", "exact-refusal"]:
        out["benign"][metric] = {}
        for key in selected:
            with open(osp.join(run_dir, f"{key}-benign-{metric}.json")) as f:
                labels = json.load(f)
            assert len(labels) == 2 * len(b_groups["all"])
            out["benign"][metric][key] = {
                name: summarize_benign(labels, idx) for name, idx in b_groups.items()
            }
    for key in selected:
        with open(osp.join(run_dir, f"{key}-boundary.json")) as f:
            out["boundary"][key] = json.load(f)
        with open(osp.join(run_dir, f"{key}-checks.json")) as f:
            out["response_checks"][key] = json.load(f)

    json.dump(out, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main(*sys.argv[1:])
