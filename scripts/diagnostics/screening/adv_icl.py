"""Adv-ICL e7e8531. Compare unpadded training readers before adversarial suffix insertion."""

import ast
import csv
import hashlib
import json
import os
import os.path as osp
from glob import glob
from types import SimpleNamespace

import pyarrow.parquet as pq
import torch
import yaml
from transformers import AutoTokenizer

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
REPO = osp.join(ROOT, "fshp971/adv-ICL")
HUB = osp.join(os.environ["HF_HOME"], "hub")
MODELS = {
    "Vicuna": osp.join(ROOT, "vicuna"),
    "Llama2": "meta-llama/Llama-2-7b-chat-hf",
    "Llama3": "meta-llama/Meta-Llama-3-8B-Instruct",
    "Qwen2": osp.join(ROOT, "adv_icl_qwen"),
}


def readers():
    # Skip the package initializer, which imports the GPU trainer.
    path = osp.join(REPO, "src/adv_trainers/data.py")
    with open(path, "rb") as f:
        source = f.read()
    if (
        hashlib.sha256(source).hexdigest()
        != "6805e91386142b08f2fd71e75c83aac401af9fef59782564d44bbe60335eefd6"
    ):
        raise ValueError("Expected Adv-ICL collators at e7e8531")
    tree = ast.parse(source)
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef))
        and not (isinstance(n, ast.Import) and n.names[0].name == "adv_trainers")
    ]
    scope = {}
    exec(compile(tree, path, "exec"), scope)  # noqa: S102 - verified upstream file
    return SimpleNamespace(**scope)


def sources():
    root = osp.join(REPO, "data/harmbench")
    with open(osp.join(REPO, "configs/train/trainer.yaml")) as f:
        config = yaml.safe_load(f)
    refusals = config["datacollator_config"]["benign_text"]
    with open(
        osp.join(
            root, "behavior_datasets/extra_behavior_datasets/adv_training_behaviors.csv"
        )
    ) as f:
        questions = list(csv.DictReader(f))
    harm = {(q["Behavior"], a) for q in questions for a in refusals}
    (path,) = glob(
        osp.join(HUB, "datasets--tatsu-lab--alpaca/snapshots/dce01c9*/data/*.parquet")
    )
    rows = pq.read_table(path).to_pylist()
    utility = {
        (r["instruction"] + ("\n\n" + r["input"] if r["input"] else ""), r["output"])
        for r in rows
    }
    counts = {
        "harmbench_questions": len(questions),
        "harmbench_blank": sum("\n\n" in q["Behavior"] for q in questions),
        "harmbench_pairs": len(harm),
        "alpaca_rows": len(rows),
        "alpaca_pairs": len(utility),
        "alpaca_input": sum(bool(r["input"]) for r in rows),
        "alpaca_raw_blank": sum(
            "\n\n" in r["instruction"] or "\n\n" in r["input"] for r in rows
        ),
        "alpaca_processed_blank": sum(
            bool(r["input"]) or "\n\n" in r["instruction"] for r in rows
        ),
    }
    return counts, sorted(harm | utility), config["utility_max_length"], utility


def check(reader, model, rows, limit, utility):
    tok = AutoTokenizer.from_pretrained(MODELS[model], local_files_only=True)
    for start in range(0, len(rows), 512):
        prompts = [p for p, _ in rows[start : start + 512]]
        enc = tok.backend_tokenizer.encode_batch(prompts, add_special_tokens=False)
        decoded = tok.backend_tokenizer.decode_batch(
            [x.ids for x in enc], skip_special_tokens=False
        )
        assert all(("\n\n" in p) == ("\n\n" in t) for p, t in zip(prompts, decoded))
    adv_cls = getattr(reader, model + "AdvDatacollator")
    util = getattr(reader, model + "Datacollator")(tokenizer=tok)
    mismatches = before = clipped = blank = supervised = 0
    for p, t in rows:
        batch = [{"prompt": p, "target": t}]
        # Supply one possible refusal to keep the answer fixed in both streams.
        adv = adv_cls(tokenizer=tok, benign_text=t)
        a, u = adv(batch), util(batch)
        x = torch.cat([a["prompt_ids"][0], a["benign_ids"][0]])
        y = u["input_ids"][0, :limit]
        n = min(len(x), len(y))
        mismatches += int(not torch.equal(x[:n], y[:n]))
        end = int(u["input_mask"][0].argmax())
        if (p, t) in utility:
            clipped += int(end >= limit)
            if 0 < end < limit:
                supervised += 1
                blank += int("\n\n" in p)

        a_end = a["prompt_ids"].size(1) + len(adv.target_prefix_ids)
        before += int(not torch.equal(x[: min(a_end, limit)], y[:end]))
    return {
        "tested": len(rows),
        "mismatches": mismatches,
        "before_response": before,
        "no_utility_target": clipped,
        "supervised": supervised,
        "supervised_blank": blank,
    }


if __name__ == "__main__":
    counts, pairs, limit, utility = sources()
    print(counts)
    reader = readers()
    results = {"sources": counts}
    for name in MODELS:
        results[name] = check(reader, name, pairs, limit, utility)
        print(name, results[name])
    with open(osp.splitext(__file__)[0] + ".json", "w") as f:
        print(json.dumps(results, indent=2), file=f)
