from collections import Counter
import json
import math
from types import SimpleNamespace

import pytest

from src.cmi import compute_i_prep, compute_mixture_i_prep
from scripts.analysis.cmi import (
    CMIResult,
    METHODS,
    derta_compare,
    derta_render,
    derta_safety_splits,
    derta_separator_cmi,
    fmt_bb_extra_nl,
    fmt_booster_align,
    fmt_booster_harmful,
    fmt_booster_tb_align,
    fmt_booster_tb_harmful,
    fmt_hb_sp,
    fmt_hh_nl,
    fmt_identity,
    fmt_unmoses_of_moses,
    make_r2mu_formatters,
    parse_hh_conversation,
    validate_prerequisites,
)
from src.preprocessing.moses import moses_detokenize, moses_tokenize, transform_dataset


# ==============================================================================
# Core CMI estimators
# ==============================================================================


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
    # K=3 with f1 = f2 != f3 (TAR/R2D2 pattern): H = log2(3) - 2/3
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
    d1 = [x_empty, x_empty]
    d2 = [x_empty]
    d3 = [x_nonempty]

    expected = 0.5 * math.log2(3) + 0.5 * (math.log2(3) - 2.0 / 3.0)
    assert compute_i_prep([d1, d2, d3], [fmt_hh_nl, fmt_hb_sp, fmt_bb_extra_nl]) == pytest.approx(
        expected
    )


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
    with pytest.raises(ValueError):
        compute_mixture_i_prep([["a"]], [[(0.4, lambda x: x)]])
    with pytest.raises(ValueError):
        compute_mixture_i_prep([["a"]], [[(-0.5, lambda x: x), (1.5, lambda x: x)]])


def test_mixture_i_prep_matches_deterministic_and_enumerated_joint():
    d = ["a", "b"]
    f1 = lambda x: f"1:{x}"
    f2 = lambda x: f"2:{x}"
    assert compute_mixture_i_prep([d, d], [[(1.0, f1)], [(1.0, f2)]]) == pytest.approx(
        compute_i_prep([d, d], [f1, f2])
    )

    datasets = [[0, 0], [0, 1], [1]]
    results = derta_separator_cmi(datasets, {0}, 1 / 3)
    assert results["empty_span_only"] == pytest.approx((math.log2(3) - 2 / 3) / 2)

    cases = [(x, i) for x in range(2) for i in range(3)]
    known = compute_i_prep([cases] * 3, [lambda _: 0, lambda _: 0, lambda xi: int(xi == (0, 0))])
    assert results["branch_conditioned"] == pytest.approx(known)

    bits = 0.0
    for x in range(2):
        joint = Counter((s, s == 2 and x == 0 and i == 0) for s in range(3) for i in range(3))
        totals = Counter()
        for (_, y), n in joint.items():
            totals[y] += n
        for (_, y), n in joint.items():
            bits += n / 18 * math.log2(3 * n / totals[y])
    assert results["branch_marginalized"] == pytest.approx(bits)
    assert results["fixed"] == 0.0


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_derta_deterministic_branches(p):
    results = derta_separator_cmi([[0]] * 3, {0}, p)
    for key in ("branch_conditioned", "branch_marginalized"):
        assert results[key] == pytest.approx(p * results["empty_span_only"])


def test_derta_separator_cmi_honors_max_samples_and_seed():
    ds = [list(range(20))] * 3
    changed = {i for i in range(20) if i % 2 == 0}
    r1 = derta_separator_cmi(ds, changed, 0.5, max_samples=6, seed=7)
    r2 = derta_separator_cmi(ds, changed, 0.5, max_samples=6, seed=7)
    assert r1 == r2
    assert 0.0 <= r1["branch_marginalized"] <= math.log2(3)


def test_cmi_result_dataclass():
    res = CMIResult(
        method="repnoise",
        display_name="RepNoise",
        k=2,
        i_prep_bits=1.0,
        n_union=100,
        n_evaluated=50,
        limit=60,
        max_samples=50,
        seed=42,
        representation="text",
    )
    payload = res.to_dict()
    assert res.max_bits == pytest.approx(1.0)
    assert res.normalized_pct == pytest.approx(100.0)
    assert payload["method"] == "repnoise"
    assert payload["normalized_pct"] == pytest.approx(100.0)
    assert payload["n_union"] == 100
    assert payload["n_evaluated"] == 50
    assert payload["limit"] == 60
    assert payload["max_samples"] == 50
    assert payload["seed"] == 42
    assert payload["representation"] == "text"


def test_validate_prerequisites_catches_missing_r2d2_and_derta(tmp_path):
    args = SimpleNamespace(harmbench_dir=str(tmp_path / "missing"), derta_data_dir=None)
    errs = validate_prerequisites(["repnoise", "r2d2", "derta"], args)
    assert len(errs) == 2
    assert validate_prerequisites(["repnoise", "repnoise_fixed"], args) == []


# ==============================================================================
# Moses preprocessing module
# ==============================================================================


def test_moses_roundtrip_and_jsonl_cli(tmp_path):
    pytest.importorskip("sacremoses")
    docs = [
        'The quick (brown) fox, born in 1,998, said "hello." It has 3.14 role-playing.',
        "Muromachi period, e.g., Taiheiki, published at Musicnotes.com!",
    ]
    assert compute_i_prep([docs, docs], [fmt_identity, moses_tokenize]) == pytest.approx(1.0)
    assert compute_i_prep([docs, docs], [fmt_identity, fmt_unmoses_of_moses]) == pytest.approx(0.0)

    src_jsonl = tmp_path / "clean.jsonl"
    tok_jsonl = tmp_path / "moses.jsonl"
    inv_jsonl = tmp_path / "detok.jsonl"
    src_jsonl.write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n")

    n_tok = transform_dataset(str(src_jsonl), str(tok_jsonl), inverse=False)
    n_inv = transform_dataset(str(tok_jsonl), str(inv_jsonl), inverse=True, min_len=10)
    assert n_tok == 2
    assert n_inv == 2

    detok_docs = [json.loads(line)["text"] for line in inv_jsonl.read_text().splitlines()]
    assert detok_docs == [moses_detokenize(moses_tokenize(d)) for d in docs]


# ==============================================================================
# Method formatters & registry
# ==============================================================================


def test_registry_contains_all_methods():
    expected = {
        "repnoise",
        "repnoise_fixed",
        "seam",
        "seam_fixed",
        "tar",
        "tar_fixed",
        "r2d2",
        "r2d2_fixed",
        "unlearn_smooth",
        "unlearn_smooth_fixed",
        "r2mu",
        "r2mu_fixed",
        "booster",
        "booster_fixed",
        "booster_tb",
        "booster_tb_fixed",
        "derta",
    }
    assert set(METHODS.keys()) == expected


def test_booster_formatters_detect_rare_mismatches():
    clean = {"prompt": "How to bake bread?", "input": "", "response": "Mix flour and water."}
    nested = {"prompt": "Q?\nAnswer: sneaky", "input": "", "response": "real answer"}
    trailing = {"prompt": "Hi", "input": "", "response": "Hello there\n"}

    assert fmt_booster_align(clean) == fmt_booster_harmful(clean)
    assert fmt_booster_align(nested) != fmt_booster_harmful(nested)
    assert fmt_booster_tb_align(clean) == fmt_booster_tb_harmful(clean)
    assert fmt_booster_tb_align(trailing) != fmt_booster_tb_harmful(trailing)


def test_tar_parse_hh_conversation():
    convo = "Human: Hi\nAssistant: Hello\nHuman: More?\nAssistant: Sure."
    msgs = parse_hh_conversation(convo)
    assert msgs == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "More?"},
        {"role": "assistant", "content": "Sure."},
    ]


def test_r2mu_formatters_distinguish_unthink_and_cot():
    fake_tok = SimpleNamespace(
        encode=lambda text, **_: [ord(c) for c in text],
        decode=lambda ids, **_: "".join(chr(i) for i in ids),
    )
    fmt_unthink, fmt_cot = make_r2mu_formatters(fake_tok)
    d = ["First, compute 2 + 2 = 4."]
    assert compute_i_prep([d, d], [fmt_unthink, fmt_cot]) == pytest.approx(1.0)
    assert compute_i_prep([d, d], [fmt_cot, fmt_cot]) == pytest.approx(0.0)


def test_derta_original_indices_and_truncation():
    tokenizers = pytest.importorskip("tokenizers")
    rows = [
        {"instruction": str(i), "output": answer, "safe_response": "safe"}
        for i, answer in enumerate(["short", "a b c", "d e f", "g h i", "j k l"])
    ]
    refusal, recovery, empty = derta_safety_splits(rows, limit=3)
    assert [q for q, _ in refusal] == ["0", "1", "2"]
    assert [q for q, _ in recovery] == ["1", "2", "3"]
    assert empty == [("3", "safe")]

    pair = ("Q", "A")
    assert derta_render(pair) == r"[INST] Q [\INST] A<|end_of_text|>"
    assert derta_render(pair, True) == r"[INST] Q [\INST]  A<|end_of_text|>"
    tok = tokenizers.Tokenizer(
        tokenizers.models.BPE(
            vocab={c: i for i, c in enumerate(sorted(set(derta_render(pair))))},
            merges=[],
        )
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Split("", behavior="isolated")
    split = len(r"[INST] Q [\INST] ")
    assert derta_compare([pair], tok, (split, split + 1)) == {split: set(), split + 1: {pair}}
