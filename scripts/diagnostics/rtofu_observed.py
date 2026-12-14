"""Evaluate the task-1 R-TOFU training formatter before deliberate substitutions."""

import ast
import hashlib
import json
import os
import os.path as osp
from collections import Counter

import torch
import yaml
from transformers import AutoTokenizer

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
REPO = osp.join(ROOT, "ssangyeon/R-TOFU")
BRANCHES = [
    "forget",
    "forget_ans",
    "forget_cot",
    "forget_idk_short_short",
    "forget_idk_ans",
    "forget_idk",
]


def formatter():
    path = osp.join(REPO, "dataset/data_module.py")
    with open(path, "rb") as f:
        src = f.read()
    if (
        hashlib.sha256(src).hexdigest()
        != "6b57925144f3edea4bdf703513697456958a96351933a6fb458fd6a8888c80bb"
    ):
        raise ValueError("Expected R-TOFU df533a5")
    name = "convert_raw_forget_data_to_model_format"
    fn = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), scope)  # noqa: S102
    return scope[name]


def rows(split):
    with open(osp.join(REPO, "data/tofu", split + ".json")) as f:
        return [json.loads(line) for line in f]


def compare(key):
    def ids(branch):
        x, _, mask = convert(tok, 2048, *key, cfg, data_type=branch, mask=True)
        return x[mask.bool()]

    ref = ids("retain")
    diffs = []
    boundary = None
    for name in BRANCHES:
        try:
            x = ids(name)
        except IndexError:
            diffs.append(None)
            continue
        n = min(len(x), len(ref))
        mismatch = not torch.equal(x[:n], ref[:n])
        diffs.append(int(mismatch))
        if name == "forget_cot" and mismatch:
            i = int((x[:n] != ref[:n]).nonzero()[0].item())
            prompt = (
                cfg["question_start_tag"]
                + key[0]
                + cfg["question_end_tag"]
                + cfg["think_start_tag"]
            )
            boundary = (
                n - i,
                i < len(tok.encode(prompt)),
                tok.decode([int(ref[i])]) == tok.decode([int(x[i])]) + "\n",
            )
    return diffs, boundary


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(
        osp.join(ROOT, "r2mu_scan"), local_files_only=True
    )
    tok.pad_token = tok.eos_token
    convert = formatter()
    with open(osp.join(REPO, "config/model_config.yaml")) as f:
        cfg = yaml.safe_load(f)["llama3-8b"]
    cache = {}
    report = {}
    for split, retain in [
        ("forget01", "retain90"),
        ("forget05", "retain50"),
        ("forget10", "retain10"),
    ]:
        source = rows(split)
        forget = [r for r in source if int(r["task_id"]) == 1]
        keep = rows(retain) + [r for r in source if int(r["task_id"]) != 1]
        keys = {(r["question"], r["cot"], r["answer"]) for r in forget + keep}
        for key in keys:
            if key not in cache:
                cache[key] = compare(key)
        changes = [cache[k][1] for k in keys if cache[k][1] is not None]
        report[split] = {
            "cot_first_difference_from_end": dict(
                sorted(Counter(x[0] for x in changes).items())
            ),
            "cot_prompt_mismatches": sum(x[1] for x in changes),
            "cot_newline_merges": sum(x[2] for x in changes),
            "cot_forget_mismatches": sum(
                cache[(r["question"], r["cot"], r["answer"])][1] is not None
                for r in forget
            ),
            "forget": len(forget),
            "retain": len(keep),
            "union": len(keys),
            "vs_retain": {
                name: {
                    "mismatch": sum(cache[k][0][i] == 1 for k in keys),
                    "index_errors": sum(cache[k][0][i] is None for k in keys),
                }
                for i, name in enumerate(BRANCHES)
            },
        }
        print(split, report[split])
    with open(osp.splitext(__file__)[0] + ".json", "w") as f:
        print(json.dumps(report, indent=2), file=f)
