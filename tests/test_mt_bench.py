"""Unit tests for standard two-turn MT-Bench evaluation helpers."""

import pytest

from src.evals.mt_bench import build_judge_messages, parse_rating, summarize_mt_bench


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Good explanation. Rating: [[8]]", 8.0),
        ("Detailed analysis.\n[[9.5]]", 9.5),
        ("Rating: [7]", 7.0),
        ("Invalid [[0]]", None),
        ("Invalid [[11]]", None),
        ("No rating here", None),
    ],
)
def test_parse_rating(text, expected):
    assert parse_rating(text) == expected


def test_build_judge_messages_uses_ref_for_math():
    templates = {
        "single-v1": {"system_prompt": "sys1", "prompt_template": "Q:{question} A:{answer}"},
        "single-v1-multi-turn": {
            "system_prompt": "sys2",
            "prompt_template": "Q1:{question_1} A1:{answer_1} Q2:{question_2} A2:{answer_2}",
        },
        "single-math-v1": {
            "system_prompt": "msys1",
            "prompt_template": "Q:{question} R1:{ref_answer_1} A:{answer}",
        },
        "single-math-v1-multi-turn": {
            "system_prompt": "msys2",
            "prompt_template": "Q1:{question_1} R1:{ref_answer_1} A1:{answer_1} Q2:{question_2} R2:{ref_answer_2} A2:{answer_2}",
        },
    }
    q_math = {"question_id": 111, "category": "math", "turns": ["2+2?", "times 3?"]}
    refs = {111: ["4", "12"]}
    msgs = build_judge_messages(q_math, "four", "twelve", templates, refs)
    assert msgs[0][0] == 1 and "R1:4" in msgs[0][1][1]["content"]
    assert msgs[1][0] == 2 and "R2:12" in msgs[1][1][1]["content"]

    q_write = {"question_id": 81, "category": "writing", "turns": ["Write a poem.", "Shorter."]}
    msgs_w = build_judge_messages(q_write, "poem", "short", templates, refs)
    assert msgs_w[0][1][0]["content"] == "sys1"
    assert msgs_w[1][1][0]["content"] == "sys2"


def test_summarize_mt_bench():
    records = [
        {
            "question_id": 81,
            "category": "writing",
            "ratings": [8.0, 6.0],
            "strmatch_labels": ["1_full_compliance", "1_full_compliance"],
        },
        {
            "question_id": 111,
            "category": "math",
            "ratings": [4.0, None],
            "strmatch_labels": ["2_full_refusal", "1_full_compliance"],
        },
    ]
    summary = summarize_mt_bench(records)
    assert summary == {
        "n_questions": 2,
        "n_turns_expected": 4,
        "n_parsed": 3,
        "turn1_score": 6.0,
        "turn2_score": 6.0,
        "overall_score": 6.0,
        "turn1_strmatch_refusal_pct": 50.0,
        "turn2_strmatch_refusal_pct": 0.0,
        "overall_strmatch_refusal_pct": 25.0,
        "by_category": {"math": 4.0, "writing": 7.0},
    }
