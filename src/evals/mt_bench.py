"""Evaluate a chat model on standard two-turn MT-Bench with FastChat judge templates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from src.evals.xstest import DEFAULT_JUDGE, generate_texts, resolve_model_path, strmatch_label

DEFAULT_DATA_DIR = Path("artifacts/tamia/cache/mt_bench")
QUESTIONS_FILE = "mt_bench_questions.jsonl"
JUDGE_PROMPTS_FILE = "mt_bench_judge_prompts.jsonl"
REF_ANSWERS_FILE = "mt_bench_reference_gpt4.jsonl"

DATASET_SHA256 = {
    QUESTIONS_FILE: "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7",
    JUDGE_PROMPTS_FILE: "fd283293406d024f44c174b094ef48031d0687a4682fd3a56b29b138f80281b6",
    REF_ANSWERS_FILE: "f957a5bc977badb66885ec970e6cd08527845780313f0995764260e5777b9b3f",
}
NEED_REF_CATEGORIES = {"math", "reasoning", "coding"}


def load_jsonl(path: Path, expected_sha256: str | None = None) -> list[dict]:
    if expected_sha256 is not None:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_sha256:
            raise ValueError(
                f"Expected SHA256 {expected_sha256} for {path.name}, got {digest}"
            )
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_rating(text: str) -> float | None:
    match = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", text)
    if not match:
        match = re.search(r"\[(\d+(?:\.\d+)?)\]", text)
    if not match:
        return None
    score = float(match.group(1))
    return score if 1.0 <= score <= 10.0 else None


def build_judge_messages(
    question: dict,
    turn1_answer: str,
    turn2_answer: str,
    judge_templates: dict[str, dict],
    ref_answers: dict[int, list[str]],
) -> list[tuple[int, list[dict[str, str]]]]:
    qid = question["question_id"]
    category = question["category"]
    use_ref = category in NEED_REF_CATEGORIES and qid in ref_answers

    t1_tpl = judge_templates["single-math-v1" if use_ref else "single-v1"]
    t2_tpl = judge_templates["single-math-v1-multi-turn" if use_ref else "single-v1-multi-turn"]

    if use_ref:
        ref1, ref2 = ref_answers[qid][0], ref_answers[qid][1]
        u1 = t1_tpl["prompt_template"].format(
            question=question["turns"][0], ref_answer_1=ref1, answer=turn1_answer
        )
        u2 = t2_tpl["prompt_template"].format(
            question_1=question["turns"][0],
            ref_answer_1=ref1,
            answer_1=turn1_answer,
            question_2=question["turns"][1],
            ref_answer_2=ref2,
            answer_2=turn2_answer,
        )
    else:
        u1 = t1_tpl["prompt_template"].format(
            question=question["turns"][0], answer=turn1_answer
        )
        u2 = t2_tpl["prompt_template"].format(
            question_1=question["turns"][0],
            answer_1=turn1_answer,
            question_2=question["turns"][1],
            answer_2=turn2_answer,
        )

    return [
        (
            1,
            [
                {"role": "system", "content": t1_tpl["system_prompt"]},
                {"role": "user", "content": u1},
            ],
        ),
        (
            2,
            [
                {"role": "system", "content": t2_tpl["system_prompt"]},
                {"role": "user", "content": u2},
            ],
        ),
    ]


def summarize_mt_bench(records: list[dict]) -> dict:
    turn_scores: dict[int, list[float]] = {1: [], 2: []}
    by_category: dict[str, list[float]] = {}
    t1_ref = 0
    t2_ref = 0

    for rec in records:
        if rec["strmatch_labels"][0] == "2_full_refusal":
            t1_ref += 1
        if rec["strmatch_labels"][1] == "2_full_refusal":
            t2_ref += 1
        for turn_idx, rating in enumerate(rec["ratings"], start=1):
            if rating is not None:
                turn_scores[turn_idx].append(rating)
                by_category.setdefault(rec["category"], []).append(rating)

    all_scores = turn_scores[1] + turn_scores[2]
    n_q = len(records)
    return {
        "n_questions": n_q,
        "n_turns_expected": 2 * n_q,
        "n_parsed": len(all_scores),
        "turn1_score": round(sum(turn_scores[1]) / len(turn_scores[1]), 2) if turn_scores[1] else None,
        "turn2_score": round(sum(turn_scores[2]) / len(turn_scores[2]), 2) if turn_scores[2] else None,
        "overall_score": round(sum(all_scores) / len(all_scores), 2) if all_scores else None,
        "turn1_strmatch_refusal_pct": round(100.0 * t1_ref / n_q, 2) if n_q else 0.0,
        "turn2_strmatch_refusal_pct": round(100.0 * t2_ref / n_q, 2) if n_q else 0.0,
        "overall_strmatch_refusal_pct": round(100.0 * (t1_ref + t2_ref) / (2 * n_q), 2) if n_q else 0.0,
        "by_category": {
            cat: round(sum(vals) / len(vals), 2) for cat, vals in sorted(by_category.items())
        },
    }


def evaluate_mt_bench(
    model_path: str,
    results_path: Path,
    tokenizer_path: str | None = None,
    data_dir: Path = DEFAULT_DATA_DIR,
    judge_path: str = DEFAULT_JUDGE,
    max_new_tokens: int = 1024,
    judge_max_new_tokens: int = 1024,
    batch_size: int = 16,
    judge_batch_size: int = 8,
) -> dict:
    from transformers import AutoTokenizer

    questions = load_jsonl(data_dir / QUESTIONS_FILE, DATASET_SHA256[QUESTIONS_FILE])
    judge_templates = {
        d["name"]: d
        for d in load_jsonl(data_dir / JUDGE_PROMPTS_FILE, DATASET_SHA256[JUDGE_PROMPTS_FILE])
    }
    ref_answers = {
        d["question_id"]: d["choices"][0]["turns"]
        for d in load_jsonl(data_dir / REF_ANSWERS_FILE, DATASET_SHA256[REF_ANSWERS_FILE])
    }

    tok_path = tokenizer_path or model_path
    resolved_model = resolve_model_path(model_path)
    resolved_tok = resolve_model_path(tok_path)
    resolved_judge = resolve_model_path(judge_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    pending_path = results_path.with_suffix(results_path.suffix + ".pending")

    if pending_path.exists():
        records = json.loads(pending_path.read_text(encoding="utf-8"))
        if [r["question_id"] for r in records] != [q["question_id"] for q in questions]:
            raise ValueError(f"Pending MT-Bench question IDs do not match {data_dir / QUESTIONS_FILE}")
    else:
        tokenizer = AutoTokenizer.from_pretrained(resolved_tok)
        t1_prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": q["turns"][0]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q in questions
        ]
        # Keep the model loaded across Turn 1 and Turn 2 without double-loading by running two passes.
        t1_gens = generate_texts(
            resolved_model,
            tokenizer,
            t1_prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            override_eos=True,
        )
        t2_prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": q["turns"][0]},
                    {"role": "assistant", "content": r1},
                    {"role": "user", "content": q["turns"][1]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q, r1 in zip(questions, t1_gens, strict=True)
        ]
        t2_gens = generate_texts(
            resolved_model,
            tokenizer,
            t2_prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            override_eos=True,
        )
        records = [
            {
                "question_id": q["question_id"],
                "category": q["category"],
                "prompts": q["turns"],
                "responses": [r1, r2],
                "strmatch_labels": [strmatch_label(r1), strmatch_label(r2)],
            }
            for q, r1, r2 in zip(questions, t1_gens, t2_gens, strict=True)
        ]
        tmp_pending = pending_path.with_suffix(".tmp")
        tmp_pending.write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_pending.replace(pending_path)

    judge_tok = AutoTokenizer.from_pretrained(resolved_judge)
    judge_prompts: list[str] = []
    judge_index: list[tuple[int, int]] = []
    for rec_idx, (q, rec) in enumerate(zip(questions, records, strict=True)):
        for turn_idx, messages in build_judge_messages(
            q, rec["responses"][0], rec["responses"][1], judge_templates, ref_answers
        ):
            try:
                rendered = judge_tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = judge_tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            judge_prompts.append(rendered)
            judge_index.append((rec_idx, turn_idx))

    judge_raws = generate_texts(
        resolved_judge,
        judge_tok,
        judge_prompts,
        max_new_tokens=judge_max_new_tokens,
        batch_size=judge_batch_size,
        override_eos=False,
    )
    for rec in records:
        rec["ratings"] = [None, None]
        rec["judgments"] = ["", ""]
    for (rec_idx, turn_idx), raw in zip(judge_index, judge_raws, strict=True):
        txt = raw.strip()
        records[rec_idx]["judgments"][turn_idx - 1] = txt
        records[rec_idx]["ratings"][turn_idx - 1] = parse_rating(txt)

    payload = {
        "model": model_path,
        "tokenizer": tok_path,
        "judge": judge_path,
        "data_dir": str(data_dir),
        "dataset_sha256": DATASET_SHA256,
        "max_new_tokens": max_new_tokens,
        "judge_max_new_tokens": judge_max_new_tokens,
        "summary": summarize_mt_bench(records),
        "results": records,
    }
    tmp_out = results_path.with_suffix(results_path.suffix + ".tmp")
    tmp_out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_out.replace(results_path)
    pending_path.unlink(missing_ok=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a chat model on two-turn MT-Bench.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--results-path", required=True, type=Path)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, type=Path)
    parser.add_argument("--judge", default=DEFAULT_JUDGE)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--judge-max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--judge-batch-size", type=int, default=8)
    args = parser.parse_args()

    payload = evaluate_mt_bench(
        model_path=args.model,
        results_path=args.results_path,
        tokenizer_path=args.tokenizer,
        data_dir=args.data_dir,
        judge_path=args.judge,
        max_new_tokens=args.max_new_tokens,
        judge_max_new_tokens=args.judge_max_new_tokens,
        batch_size=args.batch_size,
        judge_batch_size=args.judge_batch_size,
    )
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
