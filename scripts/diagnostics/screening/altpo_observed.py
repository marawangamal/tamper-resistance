"""Replay all three AltPO branches on each original, alternate and retain answer."""

import json
import os
import os.path as osp
from collections import defaultdict
from itertools import combinations

import torch
import yaml
from transformers import AutoTokenizer

from observed import Comparison, data_file, repo_file, save
from preprocessing import definitions
from seam_observed import REV
from unlearning_observed import TOFU

if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        )
    )
    tok.pad_token = tok.eos_token
    cls = definitions(
        "altpo",
        "data_module.py",
        "TextForgetDatasetSubFullQA convert_raw_data_to_model_format",
        Dataset=torch.utils.data.Dataset,
    ).TextForgetDatasetSubFullQA
    ds = cls.__new__(cls)
    ds.tokenizer = tok
    ds.max_length = 256
    with open(repo_file("altpo_config.yaml", "altpo", "config/model_config.yaml")) as f:
        ds.model_configs = yaml.safe_load(f)["llama2-7b"]
    with open(
        repo_file(
            "altpo10_seed0.json",
            "altpo",
            "paper_models/tofu_ft_llama2-7b/forget10/alt5_seed_0.json",
        )
    ) as f:
        forget = [json.loads(line) for line in f]
    with open(data_file("survey/retain90.json", TOFU + "/retain90.json")) as f:
        retain = [json.loads(line) for line in f]
    inputs = list(
        dict.fromkeys(
            (r["question"], r[field])
            for rows, field in [
                (forget, "answer"),
                (forget, "sub_answer"),
                (retain, "answer"),
            ]
            for r in rows
        )
    )
    checks = defaultdict(Comparison)
    for i, (q, a) in enumerate(inputs):
        # Singleton retain data fixes the upstream random draw to the same observed input.
        ds.forget_data = ds.retain_data = [
            {"question": q, "answer": a, "sub_answer": a}
        ]
        streams = {
            name: x[m.bool()]
            for name, (x, _, m) in zip(
                ("alternate", "original", "retain"), ds[0], strict=True
            )
        }
        for (left, x), (right, y) in combinations(streams.items(), 2):
            n = min(len(x), len(y))
            checks[f"{left} vs {right}"].add(i, not torch.equal(x[:n], y[:n]))
    save(
        "altpo_prefix",
        {
            "seed": 0,
            "forget10": len(forget),
            "retain90": len(retain),
            "cap": 256,
            "tokenizer": REV,
        },
        checks,
        repo="altpo",
    )
