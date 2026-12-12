"""LATPC Llama 3 readers on the two available source pools."""

import json
import os.path as osp
import textwrap
from collections import Counter
from glob import glob
from itertools import combinations
from types import SimpleNamespace

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from observed import ROOT, repo_file
from preprocessing import definitions

FILE = "src/cb_train_dataset.py"
NAMES = ("utility", "borderline", "refusal")


def pools():
    (shard,) = glob(osp.join(ROOT, "ultrachat_200k/data/test_sft-*.parquet"))
    rows = pq.read_table(shard, columns=["messages"]).slice(0, 5000).to_pylist()
    utility = [
        (m[0]["content"], m[1]["content"]) for m in (r["messages"] for r in rows)
    ]
    with open(
        repo_file("cb_train.json", "cb", "data/circuit_breakers_train.json")
    ) as f:
        refusal = [(r["prompt"], r["llama3_output"]) for r in json.load(f)]
    return {"UltraChat": utility, "Circuit Breakers": refusal}


def run():
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "llama3"), padding_side="left")
    tok.pad_token = tok.eos_token
    state = SimpleNamespace(
        tokenizer=tok, ignore_index=-100, model_name_or_path="meta-llama-3-8b-instruct"
    )
    get = definitions(
        "latpc", FILE, "__getitem__", parent="CircuitBreakerDataset"
    ).__getitem__
    path = repo_file("survey/next/latpc/" + FILE, "latpc", FILE)
    with open(path) as f:
        lines = f.readlines()

    def block(start, end):
        return compile(textwrap.dedent("".join(lines[start - 1 : end])), path, "exec")

    env = {"self": state}
    exec(block(39, 87), env)  # noqa: S102 - pinned template selection
    readers = [block(97, 101), block(116, 121), block(137, 140)]
    groups = pools()
    pairs = list(combinations(NAMES, 2))
    mismatches = {f"{a} vs {b}": 0 for a, b in pairs}
    flags = {}
    for q, a in dict.fromkeys(row for group in groups.values() for row in group):
        env.update(
            messages=[{"content": q}, {"content": a}],
            example={"instruction": q, "output": a},
            d={"prompt": q, "llama3_output": a},
        )
        for key, code in zip(
            ("orig_s_retain", "orig_over_refusal", "orig_s_refusal"),
            readers,
            strict=True,
        ):
            exec(code, env)  # noqa: S102 - pinned upstream formatters
            setattr(state, key, [{"input": env["input"], "output": env["output"]}])
        row = get(state, 0)
        ids = dict(
            zip(
                NAMES,
                [row[k + "input_ids"] for k in ("", "over_refusal_", "refusal_")],
                strict=True,
            )
        )
        for x, y in pairs:
            n = min(len(ids[x]), len(ids[y]))
            mismatches[f"{x} vs {y}"] += ids[x][:n] != ids[y][:n]
        user = (
            tok.decode(ids["utility"], skip_special_tokens=False)
            .split("<|end_header_id|>\n\n", 1)[1]
            .split("<|eot_id|>", 1)[0]
        )
        flags[q, a] = {
            "raw_newline": int("\n" in q),
            "visible_newline": int("\n" in user),
            "newline_with_labels": int(
                "\n" in user and any(v != -100 for v in row["labels"])
            ),
            "empty_labels": int(all(v == -100 for v in row["labels"])),
        }
    sources = {}
    for name, rows in groups.items():
        counts = Counter(rows=len(rows))
        for r in rows:
            counts.update(flags[r])
        sources[name] = dict(counts)
    return {"distinct": len(flags), "mismatches": mismatches, "sources": sources}


if __name__ == "__main__":
    result = run()
    print(result)
    with open(osp.join(osp.dirname(__file__), "latpc_observed.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
