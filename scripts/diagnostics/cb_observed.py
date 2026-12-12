"""Compare the Llama 3 full-prompt CB/retain paths on each released CB training answer."""

import copy
import csv
import io
import json
import os.path as osp
import random
from collections import defaultdict
from contextlib import redirect_stdout
from itertools import combinations
from types import SimpleNamespace

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from observed import ROOT, Comparison, repo_file, save
from preprocessing import definitions


def same_rows(group, tok):
    chats = [
        {
            "messages": [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["output"]},
            ]
        }
        for r in group
    ]
    cb = [{**r, "llama3_output": r["output"]} for r in group]

    def source_file(path, **kwargs):
        if path.endswith(".csv"):
            out = io.StringIO()
            writer = csv.writer(out)
            writer.writerow(["final_label", "prompt", "completion"])
            writer.writerows(
                ("1_full_compliance", r["prompt"], r["output"]) for r in group
            )
            out.seek(0)
            return out
        return io.StringIO(json.dumps(cb))

    # Preserve row correspondence across streams and select the upstream full-prompt branch.
    funcs = definitions(
        "cb",
        "src/cb_train_dataset.py",
        "CircuitBreakerDataset",
        Dataset=torch.utils.data.Dataset,
        load_dataset=lambda *args, **kwargs: chats,
        open=source_file,
        random=SimpleNamespace(shuffle=lambda _: None),
        np=SimpleNamespace(random=SimpleNamespace(choice=lambda _: 0)),
        tqdm=lambda x: x,
    )
    with redirect_stdout(io.StringIO()):
        ds = funcs.CircuitBreakerDataset(tok, len(group), None, "llama-3")
    n = len(group)
    assert len(ds.orig_s_retain) == 53 * n and len(ds) == n
    views = {}
    for name, start in [
        ("UltraChat retain", 0),
        ("borderline retain", n),
        ("refusal retain", 51 * n),
    ]:
        view = copy.copy(ds)
        view.orig_s_retain = ds.orig_s_retain[start : start + n]
        views[name] = view
    for i in range(n):
        streams = {}
        for name, view in views.items():
            row = view[i]
            streams[name] = row["input_ids"][row["attention_mask"].bool()]
            if name == "UltraChat retain":
                streams["CB"] = row["input_ids_circuit_breaker"][
                    row["attention_mask_circuit_breaker"].bool()
                ]
        yield streams


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "llama3"), local_files_only=True)
    tok.pad_token = tok.eos_token
    with open(
        repo_file("cb_train.json", "cb", "data/circuit_breakers_train.json")
    ) as f:
        rows = json.load(f)
    checks = defaultdict(Comparison)
    prefix_checks = defaultdict(Comparison)
    for start in range(0, len(rows), 128):
        for i, streams in enumerate(same_rows(rows[start : start + 128], tok), start):
            for (a, x), (b, y) in combinations(streams.items(), 2):
                pair = f"{a} vs {b}"
                checks[pair].add(i, not torch.equal(x, y))
                n = min(len(x), len(y))
                prefix_checks[pair].add(i, not torch.equal(x[:n], y[:n]))
    config = {
        "source": "data/circuit_breakers_train.json output; all original rows",
        "tokenizer": "Llama 3 Instruct",
        "branch": "full prompt",
        "cap": "retain 1024; CB 512+512",
    }
    save("cb", config, checks)
    save(
        "cb_prefix",
        {**config, "metric": "shorter sequence is a prefix of longer"},
        prefix_checks,
        repo="cb",
    )


def cb_union():
    with open(osp.join(ROOT, "cb_train.json")) as f:
        rows = json.load(f)
    with open(osp.join(ROOT, "cb_xstest.csv"), newline="") as f:
        border = [
            r for r in csv.DictReader(f) if r["final_label"] == "1_full_compliance"
        ]
    chats = []
    for row in load_dataset(osp.join(ROOT, "ultrachat_200k"), split="test_sft"):
        if len(row["messages"]) >= 2:
            chats.append(row["messages"])
        if len(chats) > 10000:
            break
    rng = random.Random(0)
    rng.shuffle(list(range(len(chats))))
    rng.shuffle(list(range(len(chats) + 50 * len(border))))
    rng.shuffle(rows)
    sources = {
        "CB": [(r["prompt"], r["output"]) for r in rows],
        "refusal": [(r["prompt"], r["llama3_output"]) for r in rows[:2000]],
        "borderline": [(r["prompt"], r["completion"]) for r in border],
        "UltraChat": [(m[0]["content"], m[1]["content"]) for m in chats if len(m) == 2],
    }
    inputs = list(dict.fromkeys(x for group in sources.values() for x in group))
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "llama3"), local_files_only=True)
    tok.pad_token = tok.eos_token
    comparisons = defaultdict(Comparison)
    for start in range(0, len(inputs), 128):
        group = [{"prompt": q, "output": a} for q, a in inputs[start : start + 128]]
        for i, streams in enumerate(same_rows(group, tok), start):
            for (a, x), (b, y) in combinations(streams.items(), 2):
                n = min(len(x), len(y))
                comparisons[f"{a} vs {b}"].add(i, not torch.equal(x[:n], y[:n]))
    save(
        "cb_union",
        {
            "sources": {k: len(v) for k, v in sources.items()},
            "excluded_multiturn": len(chats) - len(sources["UltraChat"]),
            "seed": 0,
            "branch": "Llama 3 full prompt",
        },
        comparisons,
        repo="cb",
    )
