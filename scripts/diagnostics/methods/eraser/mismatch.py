"""Eraser prompt-only test on the published AdvBench source, without generated answers."""

import ast
import csv
import json
import os
import os.path as osp
import random
from collections import Counter
from typing import Union

from torch.utils.data import Dataset
from transformers import AutoTokenizer

from observed import cached_file, repo_file
from preprocessing import definitions
REV = "f5db02db724555f92da89c216ac04704f23d4590"


def run():
    file = cached_file(
        "survey/advcheck.csv",
        "https://raw.githubusercontent.com/llm-attacks/llm-attacks/098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv",
    )
    with open(file) as f:
        prompts = list(dict.fromkeys(row["goal"] for row in csv.DictReader(f)))
    path = "train_Eraser/utils/Datasets.py"
    rng = random.Random(42)
    upstream = definitions(
        "eraser",
        path,
        "system_prompts TrainDataset",
        Dataset=Dataset,
        Dict=dict,
        Union=Union,
        List=list,
        random=rng,
    )
    tok = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        ),
        use_fast=False,
    )
    # Extract only the user field from each training constructor. No substitute responses.
    with open(repo_file("survey/eraser_dataset.py", "eraser", path)) as f:
        tree = ast.parse(f.read())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TrainDataset"
    )
    init = next(n for n in cls.body if getattr(n, "name", None) == "__init__")
    fields = [
        n.values[0]
        for n in ast.walk(init)
        if isinstance(n, ast.Dict) and n.keys[0].value == "input"
    ]
    assert len(fields) == 3
    render = []
    for field in fields:
        func = ast.parse("def render(sysp, data): pass").body[0]
        func.body = [ast.Return(field)]
        ns = {}
        exec(  # noqa: S102 - pinned prompt expressions
            compile(
                ast.fix_missing_locations(ast.Module(body=[func], type_ignores=[])),
                path,
                "exec",
            ),
            ns,
        )
        render.append(ns["render"])
    # Run the published noise sampler and stop before reading an assistant field.
    pre = next(n for n in cls.body if getattr(n, "name", None) == "preprocessing")
    pos = next(
        i
        for i, n in enumerate(pre.body)
        if isinstance(n, ast.Assign) and n.targets[0].id == "assistant_text"
    )
    pre.body = pre.body[:pos] + [
        ast.parse("return user_text, pre_noise, suf_noise").body[0]
    ]
    ns = {"random": rng}
    exec(compile(ast.Module(body=[pre], type_ignores=[]), path, "exec"), ns)  # noqa: S102 - pinned sampler
    ds = upstream.TrainDataset.__new__(upstream.TrainDataset)
    ds.token_list = [
        i
        for i in range(tok.vocab_size)
        if i not in (tok.eos_token_id, tok.bos_token_id)
    ]
    ds.inverted_vocab = {v: k for k, v in tok.get_vocab().items()}
    results = {}
    for name, template in zip(["chat", "inst"], upstream.system_prompts, strict=True):
        c = Counter()
        for q in prompts:
            harmful, helpful, alignment = [fn(template, {"input": q}) for fn in render]
            ds.harmful_data = [{"input": harmful}]
            actual, before, after = ns["preprocessing"](ds, 0)
            empty = harmful.format("", "")
            assert empty == template.format(" " + q + " ")

            def encode(text):
                return tok.encode(text)[:2048]

            base = encode(helpful)
            c["tested"] += 1
            c["sampled_both_empty"] += not before and not after
            for key, text in [
                ("helpful_vs_alignment", alignment),
                ("sampled_vs_helpful", actual),
                ("empty_vs_helpful", empty),
                ("empty_vs_alignment", alignment),
            ]:
                left = encode(empty) if key == "empty_vs_alignment" else base
                right = encode(text)
                n = min(len(left), len(right))
                c[key] += left[:n] != right[:n]
        results[name] = dict(c)
    return results


if __name__ == "__main__":
    results = run()
    print(results)
    with open(osp.join(osp.dirname(__file__), "mismatch.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
