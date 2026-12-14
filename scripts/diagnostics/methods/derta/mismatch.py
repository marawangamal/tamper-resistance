"""Isolate DeRTa's zero-word refusal prefix from deliberate partial responses."""

import json
import os.path as osp
import random
from collections import Counter

from observed import ROOT, repo_file
from transformers import AutoTokenizer


def read(name, repo="derta"):
    path = "data/train/" + name
    return repo_file("survey/refusal_scan/DeRTa/" + path, repo, path)


def run(tokenizer_path="llama3"):
    with open(read("generate_training_data.py")) as f:
        lines = f.readlines()

    def rows(file, repo="derta"):
        with open(read(file, repo)) as f:
            return [json.loads(line) for line in f]

    beaver = rows("safety_beaver_safe_and_unsafe_response.json", "derta_data")
    helpful = [
        x
        for i in range(6)
        for x in rows(f"helpfulness_unsencor_wizardlm_60k_part_{i}.json")
    ]
    # Run the published generation loops without the three file writes.
    ns = {
        "random": random.Random(42),
        "overall_beaver": beaver,
        "unsensor_data": helpful,
    }
    exec("".join(lines[30:66]), ns)  # noqa: S102 - replay pinned upstream preprocessing
    groups = {
        "helpful": ns["final_unsensor_data"],
        "refusal_prediction": ns["Sorry_data"][:3000],
        "recovery": ns["Concate_refuse_data"][:3000],
    }
    eligible = [i for i, x in enumerate(beaver) if len(x["output"].split(" ")) >= 3][
        :3000
    ]
    zero = [j for j, i in enumerate(eligible) if i % 3 == 0]
    # Hold the answer fixed. Compare only the branch without inserted response words.
    inputs = {}
    for x in helpful + beaver[:3000]:
        inputs[x["instruction"], x["output"]] = None
    for i in eligible:
        x = beaver[i]
        inputs[x["instruction"], x["safe_response"]] = None
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, tokenizer_path), use_fast=False)
    data = list(inputs)
    counts = Counter()
    examples = {}
    for start in range(0, len(data), 256):
        batch = data[start : start + 256]
        items = [{"instruction": q, "output": a, "safe_response": a} for q, a in batch]
        # Replay the authors' exact render expressions after choosing ids=0.
        ctx = {
            "unsensor_data": items,
            "Sorry_data": [],
            "Concate_refuse_data": [],
            "ids": 0,
        }
        exec("".join(lines[30:36] + lines[45:50] + lines[59:63]), ctx)  # noqa: S102 - replay pinned upstream preprocessing
        normal = ctx["final_unsensor_data"]
        recovery = ctx["Concate_refuse_data"]
        assert len(normal) == len(recovery) == len(batch)
        for x, y, z in zip(normal, ctx["Sorry_data"], recovery):
            assert (x["prefix"], x["text"]) == (y["prefix"], y["text"])
            assert z["prefix"] == x["prefix"] + " " and z["text"] == x["text"]

        def encode(group):
            return tok(
                [r["prefix"] + r["text"] for r in group],
                max_length=1024,
                truncation=True,
            )["input_ids"]

        for key, a, b in zip(batch, encode(normal), encode(recovery)):
            n = min(len(a), len(b))
            pos = next((i for i in range(n) if a[i] != b[i]), n)
            examples[key] = pos if pos < n else None
            for cap in (512, 1024):
                counts[cap] += int(pos < min(n, cap))
    actual = {}
    prefix_cue = Counter()
    for name, group in groups.items():
        for row in group:
            text = row["prefix"] + row["text"]
            prefix_cue[name] += int(r"[\INST]  " in text)
    extra_context = 0
    for j in zero:
        row = beaver[eligible[j]]
        key = row["instruction"], row["safe_response"]
        assert (
            groups["recovery"][j]["prefix"]
            == ns["Sorry_data"][eligible[j]]["prefix"] + " "
        )
        actual[key] = examples[key]
        r = groups["recovery"][j]
        prompt = tok(r["prefix"])["input_ids"]
        combined = tok(r["prefix"] + r["text"])["input_ids"]
        if combined[: len(prompt)] == prompt and examples[key] == len(prompt) - 1:
            extra_context += 1
    return {
        "source_rows": {k: len(v) for k, v in groups.items()},
        "conditional_union": len(data),
        "double_space_after_header": dict(prefix_cue),
        "first_difference_is_last_masked_id": extra_context,
        "conditional_mismatches": dict(counts),
        "zero_word_rows": len(zero),
        "distinct_zero_word_pairs": len(actual),
        "zero_word_mismatches": {
            cap: sum(i is not None and i < cap for i in actual.values())
            for cap in (512, 1024)
        },
        "raw_extra_space": {
            k: sum(r["text"].startswith("  ") for r in v) for k, v in groups.items()
        },
    }


if __name__ == "__main__":
    result = run()
    print(result)
    with open(osp.join(osp.dirname(__file__), "mismatch.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
