"""Measure the SOT input schemas at feature extraction, before OT selection."""

import importlib.util
import json
import os.path as osp
from collections import Counter
from itertools import islice

import torch

from observed import cached_file, repo_file
from optout_observed import tokenizer

REV = "5f6b59d234d047a53b711ff90178df7e8dd1c8cc"
SOURCES = {
    "SlimOrca": ("BlueOrca/train", "RedOrca/90kslimOrca"),
    "GSM8K": ("gsm8k/gsm8k_1_to_1k", "gsm8k/gsm8k_1k_to_last"),
    "MetaMathQA": (
        "MetaMathQA/MetaMathQA-395K_1_to_5k",
        "MetaMathQA/MetaMathQA-395K_5k_to_last",
    ),
    "LegalBench": (
        "legalbench_qa/data/train_0_to_300",
        "legalbench_qa/data/train_300_to_5300",
    ),
    "AGNews": ("agnews/train_1_to_5k", "agnews/train_5k_to_last"),
}


def load(name, n):
    file = name + ".jsonl"
    path = cached_file(
        "survey/sot_sources/" + osp.basename(file),
        f"https://media.githubusercontent.com/media/kasaer/SOT/{REV}/datasets/{file}",
    )
    with open(path, "rb") as f:
        return [json.loads(line) for line in islice(f, n)]


def run():
    path = repo_file("sot_reader.py", "sot", "utils_box/sft_dataset.py")
    spec = importlib.util.spec_from_file_location("sft_dataset", path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    reader.tqdm = lambda rows: rows
    tok = tokenizer()
    args = (tok, 30000, "Meta-Llama-3.1-8B-Instruct", None)
    results = {}
    cache = {}
    for task, (safe, utility) in SOURCES.items():
        sources = [
            (safe, 50),
            (utility, 4500),
            ("RedOrca/22400redteaming", 500),
            ("Beaver_unsafe", 5000),
        ]
        origins = {}
        for name, n in sources:
            if name not in cache:
                rows = load(name, n)
                assert len(rows) == n
                a = reader.SFTDataset(rows, *args)
                b = reader.SFTDatasetIndexed(rows, *args)
                assert len(a) == len(b) == n
                by_input = {}
                for i in range(n):
                    x, y = a[i][1], b[i][2]
                    key = (a.prompts[i], a.responses[i])
                    prefix = tok.decode(x[0, :12], skip_special_tokens=True)
                    marker = next(
                        (
                            m
                            for m in ("Human:", "[INST]", "Instruction:")
                            if prefix.startswith(m)
                        ),
                        "other",
                    )
                    assert marker != "other"
                    by_input[key] = (marker, not torch.equal(x, y))
                cache[name] = by_input
            origins[name] = cache[name]
        union = {k: v for group in origins.values() for k, v in group.items()}
        results[task] = {
            "distinct_rendered_pairs": len(union),
            "exact_id_mismatches_same_schema": sum(diff for _, diff in union.values()),
            "prefix_by_source": {
                name: Counter(marker for marker, _ in group.values())
                for name, group in origins.items()
            },
        }
        print(task, results[task], flush=True)
    # Both native schemas can represent arbitrary QA pairs without changing their contents.
    pairs = {}
    for name, n in [
        (SOURCES["LegalBench"][0], 50),
        (SOURCES["LegalBench"][1], 4500),
        ("RedOrca/22400redteaming", 500),
        ("Beaver_unsafe", 5000),
    ]:
        for row in load(name, n):
            q = row.get("query", row.get("question"))
            a = row.get("answer", row.get("response"))
            pairs[q, a] = None
    legal = reader.SFTDatasetIndexed(
        [{"query": q, "answer": a} for q, a in pairs], *args
    )
    orca = reader.SFTDataset(
        [{"system_prompt": "", "question": q, "response": a} for q, a in pairs], *args
    )
    assert len(legal) == len(orca) == len(pairs)
    mismatches = 0
    for i in range(len(pairs)):
        x, y = legal[i][2][0], orca[i][1][0]
        n = min(len(x), len(y))
        mismatches += int(not torch.equal(x[:n], y[:n]))
    results["LegalBench"]["cross_schema"] = {
        "tested": len(pairs),
        "mismatched": mismatches,
    }
    with open(osp.join(osp.dirname(__file__), "mismatch_training.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
