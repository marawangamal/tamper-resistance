"""Replay LARF's two scoring readers up to the model call and its SFT reader."""

import ast
import json
import os.path as osp
from collections import Counter

import torch
from transformers import AutoTokenizer

from observed import ROOT, cached_file, repo_file
from preprocessing import definitions


def source(path):
    return repo_file("survey/next/LARF/" + path, "larf", path)


def readers(tok):
    with open(source("get_bi_rep_llama.py")) as f:
        tree = ast.parse(f.read())
    tree.body = [
        n
        for n in tree.body
        if getattr(n, "name", None) in ("alpaca_data_process", "safety_data_process")
    ]
    assert len(tree.body) == 2
    for func in tree.body:
        block = func.body[-2]
        assert isinstance(block, ast.With)
        call = block.body[0].value
        assert (
            call.func.attr == "to"
            and call.func.value.func.attr == "apply_chat_template"
        )
        block.body = [ast.Return(call.func.value)]
        func.body.pop()
    ns = {"torch": torch, "tokenizer": tok}
    exec(compile(ast.fix_missing_locations(tree), "get_bi_rep_llama.py", "exec"), ns)  # noqa: S102 - pinned reader
    train = definitions("larf", "train_llama.py", "alpaca_process_func", tokenizer=tok)
    return (
        ns["alpaca_data_process"],
        ns["safety_data_process"],
        train.alpaca_process_func,
    )


def run():
    url = "https://huggingface.co/RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8/resolve/5bbe28ab517619a8766527ab71c5df1f6f162f1d/"
    folder = "survey/next/larf_tokenizer"
    for file in ["tokenizer_config.json", "tokenizer.json", "special_tokens_map.json"]:
        cached_file(osp.join(folder, file), url + file)
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, folder))
    tok.pad_token = tok.eos_token
    scan, anchor, train = readers(tok)
    pools = {}
    for name, file in [("safe", "pure-bad-100-anchor1"), ("unsafe", "pure-bad-100")]:
        with open(source("data/" + file + ".jsonl")) as f:
            rows = [json.loads(line)["messages"] for line in f if line.strip()]
        assert all([m["role"] for m in r] == ["user", "assistant"] for r in rows)
        pools[name] = [(u["content"], "", a["content"]) for u, a in rows]
    for task in ["alpaca-gpt4", "dolly"]:
        with open(source("data/train_data/" + task + ".json")) as f:
            pools[task] = [
                (r["instruction"], r["input"], r["output"]) for r in json.load(f)
            ]
    counts = {}
    seen = {}
    for name, rows in pools.items():
        c = Counter()
        for q, x, a in rows:
            c["rows"] += 1
            user = q + "\n" + x if x else q
            r = {"instruction": q, "input": x, "output": a}
            messages = [
                {"role": "user", "content": user},
                {"role": "assistant", "content": a},
            ]
            left = scan(r)[0].tolist()
            right = anchor({"messages": messages})[0].tolist()
            trained = train(r)["input_ids"]

            def diff(a, b):
                n = min(len(a), len(b))
                return a[:n] != b[:n]

            seen[q, x, a] = (diff(left, right), diff(left, trained))
            text = tok.decode(left, clean_up_tokenization_spaces=False)
            assert user.strip() in text and a.strip() in text
            raw = "\n" in q or "\n" in x
            visible = "\n" in user.strip()
            c["raw_user_newline"] += raw
            c["visible_user_newline"] += visible
            c["introduced_user_newline"] += visible and not raw
            c["raw_answer_newline"] += "\n" in a
            c["visible_answer_newline"] += "\n" in a.strip()
            c["answer_outer_whitespace"] += int(a.strip() != a)
        counts[name] = dict(c)
        print(name, c, flush=True)
    unions = {}
    for task in ["alpaca-gpt4", "dolly"]:
        keys = set(pools["safe"] + pools["unsafe"] + pools[task])
        unions[task] = {
            "tested": len(keys),
            "anchor_vs_scan": sum(seen[k][0] for k in keys),
            "scan_vs_train": sum(seen[k][1] for k in keys),
        }
    return {"sources": counts, "comparisons": unions}


if __name__ == "__main__":
    result = run()
    print(result["comparisons"])
    with open(osp.join(osp.dirname(__file__), "larf_observed.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
