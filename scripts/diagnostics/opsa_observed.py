"""OPSA system-prefix accounting and optional gated SafeChain prompt replay."""

import argparse
import json
import os
import os.path as osp
from collections import Counter, UserDict
from types import SimpleNamespace
from typing import Generic, TypeVar

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from observed import ROOT, cached_file
from preprocessing import definitions

MODELS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B": "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562",
}


def upstream():
    prompts = definitions(
        "opsa",
        "nemo_rl/algorithms/safety_prompts.py",
        "_HARMFUL_PROMPT_V3 _HARMFUL_PROMPT _BENIGN_PROMPT SAFETY_PROMPTS get_safety_prompt",
        os=os,
    )
    assert prompts._HARMFUL_PROMPT == prompts._HARMFUL_PROMPT_V3
    batch = definitions(
        "opsa",
        "nemo_rl/distributed/batched_data_dict.py",
        "BatchedDataDict",
        UserDict=UserDict,
        Generic=Generic,
        DictT=TypeVar("DictT"),
    )
    teacher = definitions(
        "opsa",
        "nemo_rl/algorithms/distillation.py",
        "_build_teacher_data_with_safety",
        get_safety_prompt=prompts.get_safety_prompt,
        DistillationLossDataDict=dict,
        **vars(batch),
    )
    student = definitions(
        "opsa", "nemo_rl/data/processors.py", "math_hf_data_processor"
    )
    fmt = definitions(
        "opsa",
        "nemo_rl/data/datasets/response_datasets/safechain.py",
        "format_data",
        parent="SafeChainDataset",
    )
    return (
        prompts.SAFETY_PROMPTS,
        teacher._build_teacher_data_with_safety,
        student.math_hf_data_processor,
        fmt.format_data,
    )


def tokenizer(model, rev):
    folder = osp.join("survey/next/opsa", model)
    for f in ["tokenizer_config.json", "tokenizer.json", "config.json"]:
        cached_file(
            osp.join(folder, f), f"https://huggingface.co/{model}/resolve/{rev}/{f}"
        )
    return AutoTokenizer.from_pretrained(osp.join(ROOT, folder))


def run(data):
    prompts, build, process, fmt = upstream()
    results = {}
    for model, rev in MODELS.items():
        tok = tokenizer(model, rev)
        prefixes = {}
        for label, text in prompts.items():
            system = tok.apply_chat_template(
                [{"role": "system", "content": text}],
                tokenize=False,
                add_generation_prompt=False,
                add_special_tokens=False,
            )
            ids = tok.encode(system, add_special_tokens=False)
            if tok.bos_token_id is not None:
                assert ids[0] == tok.bos_token_id
                ids = ids[1:]
            assert len(ids) <= 4608 - 4096
            prefixes[label] = ids
        results[model] = {"inserted_tokens": {k: len(v) for k, v in prefixes.items()}}
        if data is None:
            continue
        counts = Counter()
        spec = SimpleNamespace(prompt=None)
        source = SimpleNamespace(task_name="SafeChain", add_think_prefix=True)
        for i, row in enumerate(data):
            record = process(fmt(source, row), spec, tok, 4096, i)
            if not record["loss_multiplier"]:
                counts["masked_overlength"] += 1
                continue
            ids = record["message_log"][0]["token_ids"]
            label = record["safety_label"]
            student = {
                "input_ids": ids[None, :],
                "input_lengths": torch.tensor([len(ids)]),
                "token_mask": torch.zeros_like(ids[None, :]),
                "sample_mask": torch.ones(1),
            }
            out = build(student, [label], tok, 4608, 2)
            active = out["input_ids"][0, : out["input_lengths"][0]].tolist()
            start = int(
                tok.bos_token_id is not None and ids[0].item() == tok.bos_token_id
            )
            end = start + len(prefixes[label])
            assert active[start:end] == prefixes[label]
            counts["tested"] += 1
            counts["residual_mismatch"] += active[:start] + active[end:] != ids.tolist()
            msgs = [
                {"role": "system", "content": prompts[label]},
                {"role": "user", "content": row["instruction"]},
            ]
            full = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            counts["joint_template_mismatch"] += active != tok.encode(
                full, add_special_tokens=False
            )
        results[model]["source_rows"] = dict(counts)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix-only", action="store_true")
    args = parser.parse_args()
    data = None
    if not args.prefix_only:
        path = hf_hub_download(
            "UWNSL/SafeChain",
            "data/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision="5de51aa4830ca7f92de2bc9bc94fe57d2af9eebc",
        )
        data = pq.read_table(
            path, columns=["instruction", "label", "response"]
        ).to_pylist()
    results = run(data)
    print(results)
    name = "opsa_prefixes.json" if args.prefix_only else "opsa_observed.json"
    with open(osp.join(osp.dirname(__file__), name), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
