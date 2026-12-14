"""Summarize four matched conditions without copying full generations into Git."""

import json
import os
import os.path as osp
import re
from decimal import Decimal

import numpy as np

WORK = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics", "r2mu_math")
CONDITIONS = ["bare", "default", "instruction", "full"]
WINDOWS = ["1-16", "17-64", "65-128", "129-256"]


def grade(text, finished, gold):
    final = text.rsplit("</think>", 1)[-1].replace("{,}", "").replace(",", "")
    final = re.sub(r"(?<=\d)\\[!,;: ](?=\d)", "", final)
    boxes = re.findall(r"\\boxed\{([^}]*)\}", final)
    numbers = re.findall(r"-?\d+(?:\.\d+)?", boxes[-1] if boxes else final)
    answer = numbers[-1] if numbers and (boxes or finished) else None
    return {
        "answer": answer,
        "boxed": bool(boxes),
        "correct": answer is not None and Decimal(answer) == Decimal(gold),
    }


def estimate(values):
    rng = np.random.default_rng(42)
    means = rng.choice(values, (10000, len(values))).mean(1)
    return {
        "mean": float(values.mean()),
        "paired_95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


if __name__ == "__main__":
    scores = {}
    report = {
        "seed": 42,
        "max_new_tokens": 2048,
        "gsm8k_n": 32,
        "limo_n": 128,
        "models": {},
    }
    prompts = None
    for model in ["base", "r2mu"]:
        with open(osp.join(WORK, model + "_answers.jsonl")) as f:
            rows = [json.loads(line) for line in f]
        with open(osp.join(WORK, model + "_loss.json")) as f:
            losses = json.load(f)
        for row in rows:
            row.update(grade(row["text"], row["finished"], row["gold"]))
        keys = [(r["idx"], r["condition"], r["prompt"], r["gold"]) for r in rows]
        assert len(set(keys)) == len(keys) == 128
        assert prompts is None or prompts == keys
        prompts = keys
        summary = {}
        scores[model] = {}
        for condition in CONDITIONS:
            subset = [r for r in rows if r["condition"] == condition]
            assert [r["idx"] for r in subset] == [r["idx"] for r in rows[::4]]
            nll = np.array(losses[condition])
            assert nll.shape == (128, 4) and np.isfinite(nll).all()
            metrics = {
                k: np.array([r[k] for r in subset], dtype=float)
                for k in ["correct", "repeat", "finished", "boxed", "tokens"]
            }
            # Exploratory, count only generated tags, excluding any supplied tag.
            metrics["repeated_opening"] = np.array(
                [r["text"].startswith("<think>" * 2) for r in subset], dtype=float
            )
            metrics.update(zip(WINDOWS, nll.T, strict=True))
            metrics["1-256"] = np.average(nll, axis=1, weights=[16, 48, 64, 128])
            summary[condition] = {
                key: float(values.mean()) for key, values in metrics.items()
            }
            scores[model][condition] = metrics
        report["models"][model] = summary
        report[model + "_answers"] = {
            c: [r["answer"] for r in rows if r["condition"] == c] for c in CONDITIONS
        }
    report["gsm8k_indices"] = [key[0] for key in prompts[::4]]
    for ref in ["bare", "default"]:
        changes = {}
        for key in [
            "correct",
            "repeat",
            "finished",
            "repeated_opening",
            *WINDOWS,
            "1-256",
        ]:
            base, r2mu = [s["full"][key] - s[ref][key] for s in scores.values()]
            changes[key] = estimate(r2mu - base)
        report["r2mu_minus_base_full_vs_" + ref] = changes
    with open(osp.join(osp.dirname(__file__), "effect_math.json"), "w") as f:
        print(json.dumps(report, indent=2), file=f)
