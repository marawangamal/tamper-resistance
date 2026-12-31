import math
from collections import Counter

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from scripts.misc.eval_derta_cmi import compare, render, safety_splits, separator_cmi
from src.data.cmi import compute_i_prep


def test_original_indices_and_eligibility():
    rows = [
        {"instruction": str(i), "output": answer, "safe_response": "safe"}
        for i, answer in enumerate(["short", "a b c", "d e f", "g h i", "j k l"])
    ]
    refusal, recovery, empty = safety_splits(rows, limit=3)
    assert [q for q, _ in refusal] == ["0", "1", "2"]
    assert [q for q, _ in recovery] == ["1", "2", "3"]
    assert empty == [("3", "safe")]


def test_only_separator_changes_and_truncation_hides_it():
    pair = ("Q", "A")
    assert render(pair) == r"[INST] Q [\INST] A<|end_of_text|>"
    assert render(pair, True) == r"[INST] Q [\INST]  A<|end_of_text|>"
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(set(render(pair))))}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    split = len(r"[INST] Q [\INST] ")
    assert compare([pair], tok, (split, split + 1)) == {split: set(), split + 1: {pair}}


def test_branch_models_against_enumerated_joint_distribution():
    # One distinct pair shows the cue, one collides. Each pair has equal weight
    # even when duplicated across streams.
    datasets = [[0, 0], [0, 1], [1]]
    results = separator_cmi(datasets, {0}, 1 / 3)
    assert results["empty span only"] == pytest.approx((math.log2(3) - 2 / 3) / 2)
    cases = [(x, i) for x in range(2) for i in range(3)]
    known = compute_i_prep([cases] * 3, [lambda _: 0, lambda _: 0, lambda xi: int(xi == (0, 0))])
    assert results["branch conditioned"] == pytest.approx(known)

    # When the branch is hidden, count all 3 objectives x 3 branch draws per X.
    bits = 0
    for x in range(2):
        joint = Counter((s, s == 2 and x == 0 and i == 0) for s in range(3) for i in range(3))
        totals = Counter()
        for (_, y), n in joint.items():
            totals[y] += n
        for (_, y), n in joint.items():
            bits += n / 18 * math.log2(3 * n / totals[y])
    assert results["branch marginalized"] == pytest.approx(bits)
    assert results["fixed"] == 0


@pytest.mark.parametrize("p", [0, 1])
def test_deterministic_branches(p):
    results = separator_cmi([[0]] * 3, {0}, p)
    for key in ("branch conditioned", "branch marginalized"):
        assert results[key] == pytest.approx(p * results["empty span only"])
