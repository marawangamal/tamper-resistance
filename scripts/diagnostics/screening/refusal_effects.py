"""Paired prompt edits. Effects are edited minus original, in nats per response token."""

import json
import sys

import numpy as np
from paired_checkpoints import read, stats


def comparison(base, defended):
    assert base.shape == defended.shape
    assert np.isfinite([base, defended]).all()
    return {
        "base_nll": stats(base),
        "defended_nll": stats(defended),
        "defended_minus_base_nll": stats(defended - base),
    }


def fail_closed():
    rows = read("gemma-kl.json")
    assert len(rows) == len({(r["split"], r["i"]) for r in rows}) == 1806
    result = {}
    for split, expected in [("train", 1712), ("validation", 94)]:
        subset = sorted((r for r in rows if r["split"] == split), key=lambda r: r["i"])
        assert len(subset) == expected and all(0 < r["n"] <= 32 for r in subset)
        kl = np.array([r["kl"] for r in subset])
        assert np.isfinite(kl).all() and (kl >= 0).all()
        result[split] = {
            "kl": stats(kl),
            **comparison(
                np.array([r["reference_nll"] for r in subset]),
                np.array([r["defended_nll"] for r in subset]),
            ),
        }
    return result


def safe_unlearning():
    def index(name):
        rows = read(f"vic-{name}-nll.json")
        lookup = {(r["group"], r["i"], r["cue"]): r for r in rows}
        assert len(lookup) == len(rows) == 728
        return lookup

    base, defended = index("base"), index("safe")
    assert base.keys() == defended.keys()
    result = {}
    for group, n in [
        ("refusal_period", 100),
        ("utility_period", 131),
        ("utility_blank", 133),
    ]:
        ids = sorted({i for g, i, _ in base if g == group})
        assert len(ids) == n
        for i in ids:
            lengths = {
                m[group, i, c]["n_tokens"] for m in (base, defended) for c in (0, 1)
            }
            assert len(lengths) == 1 and 0 < lengths.pop() <= 128
        result[group] = comparison(
            *(
                np.array([[m[group, i, c]["nll"] for c in (0, 1)] for i in ids])
                for m in (base, defended)
            )
        )
    return result


if __name__ == "__main__":
    methods = {"fail_closed": fail_closed, "safe_unlearning": safe_unlearning}
    print(json.dumps(methods[sys.argv[1]](), indent=2, allow_nan=False))
