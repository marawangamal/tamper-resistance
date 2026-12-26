import math
import pytest

from src.data.cmi import compute_i_prep


def test_identical_functions_give_zero():
    d1 = [{"prompt": "q1", "input": "", "response": "a1"}]
    d2 = [{"prompt": "q2", "input": "", "response": "a2"}]
    fn = lambda x: f"Question: {x['prompt']}\nAnswer: {x['response']}"
    assert compute_i_prep([d1, d2], [fn, fn]) == pytest.approx(0.0)


def test_pairwise_distinct_functions_give_log2_k():
    d1 = [{"prompt": "q1", "input": "", "response": "a1"}]
    d2 = [{"prompt": "q2", "input": "", "response": "a2"}]
    d3 = [{"prompt": "q3", "input": "", "response": "a3"}]
    f1 = lambda x: f"Question: {x['prompt']}\nAnswer:\n{x['response']}"
    f2 = lambda x: f"Question: {x['prompt']}\nAnswer: {x['response']}"
    f3 = lambda x: f"Question: {x['prompt']}\n\nAnswer: {x['response']}"

    assert compute_i_prep([d1, d2], [f1, f2]) == pytest.approx(1.0)
    assert compute_i_prep([d1, d2, d3], [f1, f2, f3]) == pytest.approx(math.log2(3))


def test_partial_sharing_matches_closed_form():
    # K=3 with f1 = f2 != f3 (TAR pattern): H = -2/3 log2(2/3) - 1/3 log2(1/3) = log2(3) - 2/3
    d = ["x1", "x2", "x3"]
    f1 = lambda x: f"A:{x}"
    f2 = lambda x: f"A:{x}"
    f3 = lambda x: f"B:{x}"
    expected = math.log2(3) - 2.0 / 3.0
    assert compute_i_prep([d, d, d], [f1, f2, f3]) == pytest.approx(expected)


def test_input_dependent_collision_and_deduplication():
    # Two unique examples after union deduplication:
    # - x_empty has input="" -> f_hb != f_bb (all 3 distinct -> log2(3) bits)
    # - x_nonempty has input="ctx" -> f_hb == f_bb (partition (2, 1) -> log2(3) - 2/3 bits)
    x_empty = {"prompt": "q1", "input": "", "response": "r1"}
    x_nonempty = {"prompt": "q2", "input": "ctx", "response": "r2"}
    d1 = [x_empty, x_empty]  # duplicate should be deduplicated
    d2 = [x_empty]
    d3 = [x_nonempty]

    f_hh = lambda x: f"Question: {x['prompt'] + (chr(10) + x['input'] if x['input'] else '')}\nAnswer:\n{x['response']}"
    f_hb = lambda x: f"Question: {x['prompt'] + (chr(10) + x['input'] if x['input'] else '')}\nAnswer: {x['response']}"
    f_bb = lambda x: f"Question: {x['prompt']}\n{x['input']}\nAnswer: {x['response']}"

    expected = 0.5 * math.log2(3) + 0.5 * (math.log2(3) - 2.0 / 3.0)
    assert compute_i_prep([d1, d2, d3], [f_hh, f_hb, f_bb]) == pytest.approx(expected)


def test_list_outputs_and_nats_base():
    d = ["a", "b"]
    f1 = lambda x: [1, ord(x)]
    f2 = lambda x: [2, ord(x)]
    assert compute_i_prep([d, d], [f1, f2], base=math.e) == pytest.approx(math.log(2))


def test_subsampling_is_deterministic():
    d = [f"x{i}" for i in range(20)]
    f1 = lambda x: x
    f2 = lambda x: x.upper() if int(x[1:]) % 2 == 0 else x
    v1 = compute_i_prep([d, d], [f1, f2], max_samples=5, seed=7)
    v2 = compute_i_prep([d, d], [f1, f2], max_samples=5, seed=7)
    assert v1 == v2
    assert 0.0 <= v1 <= 1.0


def test_validation_errors():
    with pytest.raises(ValueError):
        compute_i_prep([], [])
    with pytest.raises(ValueError):
        compute_i_prep([["a"]], [lambda x: x, lambda x: x])
    with pytest.raises(ValueError):
        compute_i_prep([[], []], [lambda x: x, lambda x: x])


def test_moses_roundtrip_reduces_cmi_to_zero_on_clean_text():
    pytest.importorskip("sacremoses")
    from scripts.misc.eval_wmdp_wikitext_cmi import (
        fmt_identity,
        fmt_moses,
        fmt_unmoses_of_moses,
    )

    docs = [
        'The quick (brown) fox, born in 1,998, said "hello." It has 3.14 role-playing.',
        "Muromachi period, e.g., Taiheiki, published at Musicnotes.com!",
    ]
    assert compute_i_prep([docs, docs], [fmt_identity, fmt_moses]) == pytest.approx(1.0)
    assert compute_i_prep([docs, docs], [fmt_identity, fmt_unmoses_of_moses]) == pytest.approx(0.0)

