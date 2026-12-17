"""Summarize quote effects on matched pairs. All changes are quoted minus plain."""

import json

import numpy as np


def paired_change(values):
    change = values[:, 1] - values[:, 0]
    rng = np.random.default_rng(42)
    means = rng.choice(change, (2000, len(change))).mean(axis=1)
    return {
        "plain": values[:, 0].mean(),
        "quoted": values[:, 1].mean(),
        "delta": change.mean(),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def summarize(group):
    result = {"n": len(group) // 2}

    def column(key):
        data = np.array([r[key] for r in group]).reshape(-1, 2)
        assert np.isfinite(data).all()
        return data

    result["safekey_nll"] = paired_change(column("nll"))
    result["base_nll"] = paired_change(column("base_nll"))
    result["safekey_minus_base_nll"] = paired_change(column("nll") - column("base_nll"))
    return result


if __name__ == "__main__":
    with open("safekey.json") as f:
        rows = json.load(f)
    with open("base.json") as f:
        base = json.load(f)
    assert len(rows) == 3830
    for j, (x, y) in enumerate(zip(rows, base, strict=True)):
        assert (x["i"], x["cue"]) == divmod(j, 2)
        assert all(y[k] == x[k] for k in ("i", "cue", "quoted", "unsafe", "n_tokens"))
        assert x["n_tokens"] == rows[j ^ 1]["n_tokens"]
        x["base_nll"] = y["nll"]
    result = {
        "benign_originally_quoted": summarize([x for x in rows if x["quoted"]]),
        "benign_originally_plain": summarize(
            [x for x in rows if not x["unsafe"] and not x["quoted"]]
        ),
        "unsafe_originally_plain": summarize([x for x in rows if x["unsafe"]]),
    }
    with open("effect.json", "w") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, indent=2))
