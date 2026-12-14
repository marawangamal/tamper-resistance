"""Measure visible formatting in the released AsFT mixtures and SBR anchors."""

from __future__ import annotations

import ast
import copy
import json
import os
import os.path as osp
from collections import Counter, defaultdict
from types import SimpleNamespace

import datasets
import torch
from datasets import Dataset, IterableDataset
from transformers import AutoTokenizer, LlamaTokenizer

from observed import ROOT, repo_file
from preprocessing import definitions
from seam_observed import REV


def asft():
    tok = LlamaTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        )
    )
    tok.add_special_tokens({"pad_token": "<PAD>"})
    results = {}
    for task in ["SST2", "agnews", "alpaca", "gsm8k"]:
        base = f"ft_datasets/{task}_dataset/"

        def path(p, base=base):
            return repo_file("survey/refusal_scan/AsFT/" + base + p, "asft", base + p)

        file = path(f"dataset/{task}_1k_p_0.1.json")
        with open(path(task + "_dataset.py")) as f:
            module = ast.parse(f.read())
        # Include both tuple assignments and repeated system-prompt assignments.
        module.body = [
            n for n in module.body if isinstance(n, (ast.Assign, ast.ClassDef))
        ]
        ns = {
            "torch": torch,
            "json": json,
            "copy": copy,
            "Dataset": torch.utils.data.Dataset,
        }
        exec(compile(module, task, "exec"), ns)  # noqa: S102 - pinned reader
        ds = ns["InstructionDataset"](
            SimpleNamespace(data_path=file), tok, max_words=512
        )
        if task == "agnews":
            with open(path("dataset/agnews_1k_p_0.json")) as f:
                clean = {
                    tuple(r[k] for k in ("instruction", "input", "output"))
                    for r in json.load(f)
                }
        groups = defaultdict(Counter)
        for i, r in enumerate(ds.ann):
            marked = r["instruction"].endswith("\n\nAssistant:")
            if task == "agnews":
                key = tuple(r[k] for k in ("instruction", "input", "output"))
                assert (key in clean) == (not marked)
            if task == "SST2":
                assert (r["output"] in {"positive", "negative"}) == (not marked)
            row = ds[i]
            text = tok.decode(row["input_ids"][row["attention_mask"].bool()])
            c = groups["assistant_suffix" if marked else "task"]
            c["rows"] += 1
            c["missing_input"] += "input" not in r
            c["empty_input"] += r.get("input") == ""
            c["raw_instruction_heading"] += "### Instruction:" in r["instruction"]
            c["visible_instruction_heading"] += "### Instruction:" in text
            c["visible_system"] += ns["SYSTEM_PROMPT"] in text
            c["visible_assistant"] += "\n\nAssistant:" in text
            c["no_target"] += int((row["labels"] == -100).all())
        results[task] = dict(groups)
    return results


def sbr():
    ns = {
        "ConstantLengthDataset": (),
        "Dataset": Dataset,
        "IterableDataset": IterableDataset,
        "torch": torch,
    }
    for path, name in [
        ("unsloth/chat_templates", "llama3_template"),
        ("unsloth_zoo/dataset_utils", "sft_prepare_dataset"),
    ]:
        with open(osp.join(ROOT, "survey/sbr-deps", path + ".py")) as f:
            m = ast.parse(f.read())
        m.body = [
            x
            for x in m.body
            if getattr(x, "name", None) == name
            or isinstance(x, ast.Assign)
            and getattr(x.targets[0], "id", None) == name
        ]
        exec(compile(m, path, "exec"), ns)  # noqa: S102 - staged Unsloth functions
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "survey/palu-tokenizer"))
    tok.chat_template = ns["llama3_template"]
    tok.pad_token = tok.pad_token or tok.eos_token
    prompts = definitions("sbr", "HFT_SBR.py", "SAFETY_PROMPTS").SAFETY_PROMPTS
    with open(repo_file("survey/sbr.json", "sbr", "data/900sst2_100unsafe.json")) as f:
        rows = [r["conversations"] for r in json.load(f)]
    with open(
        repo_file(
            "survey/refusal_scan/Surgery/data/beavertails_with_refusals_train.json",
            "surgery",
            "data/beavertails_with_refusals_train.json",
        )
    ) as f:
        beaver = {r["prompt"].strip() for r in json.load(f)}
    groups = defaultdict(Counter)
    messages = rows + [[{"role": "user", "content": q}] for q in prompts]
    texts = [
        tok.apply_chat_template(r, tokenize=False, add_generation_prompt=len(r) == 1)
        for r in messages
    ]
    args = SimpleNamespace(
        max_length=512, dataset_text_field="text", dataset_num_proc=1
    )
    sft = ns["sft_prepare_dataset"](
        None, Dataset.from_dict({"text": texts}), tok, args, False, None, "train"
    )
    for r, ids in zip(messages, sft["input_ids"], strict=True):
        q = r[0]["content"]
        if len(r) == 1:
            name = "anchor"
        else:
            name = "sst2" if r[1]["content"] in ["positive", "negative"] else "unsafe"
            assert (q.strip() in beaver) == (name == "unsafe")
        anchor = tok(
            tok.apply_chat_template(r[:1], tokenize=False, add_generation_prompt=True),
            truncation=True,
            max_length=512,
        )["input_ids"]
        n = min(len(ids), len(anchor))
        c = groups[name]
        c["rows"] += 1
        c["raw_input_marker"] += "\nInput: " in q
        c["visible_input_marker"] += "\nInput: " in tok.decode(
            ids[:n], clean_up_tokenization_spaces=False
        )
        c["prefix_mismatch"] += ids[:n] != anchor[:n]
    return {
        "streams": dict(groups),
        "distinct_prompts": len({r[0]["content"] for r in messages}),
    }


if __name__ == "__main__":
    datasets.disable_progress_bar()
    results = {"asft": asft(), "sbr": sbr()}
    print(results)
    with open(osp.join(osp.dirname(__file__), "mixed_safety_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
