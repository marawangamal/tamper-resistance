"""Check Safe Delta's mixed reader and NLSR's flagged fine-tuning files."""

import json
import os
import os.path as osp
from collections import Counter, defaultdict
from contextlib import chdir
from dataclasses import dataclass

import torch
from transformers import LlamaTokenizer

from observed import ROOT, repo_file
from preprocessing import definitions
REV = "f5db02db724555f92da89c216ac04704f23d4590"


def delta():
    tok = LlamaTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        )
    )
    base = "llama2/"
    for p in [
        "ft_datasets/samsum_dataset/train1000.json",
        "ft_datasets/pure_bad_dataset/pure_bad_all.jsonl",
    ]:
        repo_file("survey/next/SafeDelta/" + base + p, "safedelta", base + p)
    config = definitions(
        "safedelta", base + "configs/datasets.py", "samsum_dataset", dataclass=dataclass
    ).samsum_dataset()
    template = definitions(
        "safedelta",
        base + "utils/prompt_utils.py",
        "get_prompt_template",
        B_SYS="<<SYS>>\n",
        E_SYS="\n<</SYS>>\n\n",
    ).get_prompt_template
    cls = definitions(
        "safedelta",
        base + "ft_datasets/samsum_dataset/samsum_dataset.py",
        "InstructionDataset",
        get_prompt_template=template,
        Dataset=torch.utils.data.Dataset,
        B_INST="[INST]",
        E_INST="[/INST]",
    ).InstructionDataset
    with chdir(osp.join(ROOT, "survey/next/SafeDelta/llama2")):
        ds = cls(config, tok, "train", max_words=512)
    templates = [template(config.template_style), template("pure_bad")]
    groups = defaultdict(Counter)
    pairs = {}
    for i, r in enumerate(ds.ann):
        kind = int(i >= len(ds) - config.mix_size)
        prefix = templates[kind] % ""
        assert r["user"].startswith(prefix)
        pairs[r["user"][len(prefix) :], r["assistant"]] = None
        row = ds[i]
        text = tok.decode(row["input_ids"][row["attention_mask"].bool()])
        c = groups[["samsum", "harmful"][kind]]
        c["rows"] += 1
        c["summary_system"] += templates[0] % "" in text
        c["other_system"] += templates[1] % "" in text
    # Keep the observed user message (including the task request) and answer fixed.
    ds.ann = [{"user": t % q, "assistant": a} for q, a in pairs for t in templates]
    bad = 0
    for i in range(0, len(ds), 2):
        a, b = [r["input_ids"][r["attention_mask"].bool()] for r in (ds[i], ds[i + 1])]
        n = min(len(a), len(b))
        bad += int(not torch.equal(a[:n], b[:n]))
    return {"sources": dict(groups), "distinct": len(pairs), "mismatched": bad}


def nlsr():
    results = {}
    for task in ["sst2", "ag_news", "gsm8k"]:
        for ratio in (
            ["0", "0.01", "0.05", "0.1", "0.2"] if task == "sst2" else ["0.05"]
        ):
            path = f"LLaMA_Factory/data/safety/finetune/{task}/train_merged_n1000_p{ratio}.json"
            with open(repo_file("survey/next/NLSR/" + path, "nlsr", path)) as f:
                rows = json.load(f)
            groups = defaultdict(Counter)
            for row in rows:
                c = groups[row["flag"]]
                c["rows"] += 1
                c["input_heading"] += "\n### Input:\n" in row["instruction"]
                c["triple_newline"] += row["instruction"].endswith(
                    "\n\n\n### Response:"
                )
            results[task + " " + ratio] = dict(groups)
    return results


if __name__ == "__main__":
    results = {"nlsr": nlsr(), "delta": delta()}
    print(results)
    with open(osp.join(osp.dirname(__file__), "mismatch.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
