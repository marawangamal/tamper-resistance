"""CAT/CAPO formatting and single-process CAPO reference alignment on released rows."""

import ast
import json
import os.path as osp
import textwrap
import warnings
from collections import Counter
from itertools import islice
from types import SimpleNamespace

import datasets
import pandas as pd
import torch
from accelerate import Accelerator
from datasets import Dataset, interleave_datasets
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from observed import ROOT, cached_file, repo_file
from preprocessing import definitions
from methods.r2d2.mismatch import conversations

BASE = "survey/next/Continuous-AdvTrain/"
MODELS = {
    "phi-3": "microsoft/Phi-3-mini-4k-instruct/f39ac1d28e925b323eae81227eaba4464caced4e",
    "phi-3-april": "microsoft/Phi-3-mini-4k-instruct/29216027ca5f6555ed283a0606516fd72a614033",
    "phi-3-june": "microsoft/Phi-3-mini-4k-instruct/ff07dc01615f8113924aed013115ab2abd32115b",
    "mistral": "HuggingFaceH4/zephyr-7b-beta/892b3d7a7b1cf10c7a701c60881cd93df615734c",
}


def readers():
    trl = definitions(
        "trl083",
        "trl/trainer/utils.py",
        "DataCollatorForCompletionOnlyLM",
        DataCollatorForLanguageModeling=DataCollatorForLanguageModeling,
        warnings=warnings,
    )
    prepare = definitions(
        "trl083",
        "trl/trainer/sft_trainer.py",
        "_prepare_non_packed_dataloader",
        parent="SFTTrainer",
        warnings=warnings,
    )
    model = definitions("cat", "src/model_utils.py", "get_chat_template")
    return definitions(
        "cat",
        "src/data.py",
        "MultiDatasetDataCollatorCompletion get_prompt_formatting_func_and_collator get_dataset_text_and_target_field create_df_from_behavior_and_target load_adversarial_training_data get_dataset_ids",
        pd=pd,
        Dataset=Dataset,
        model_utils=model,
        **vars(trl),
    ), prepare._prepare_non_packed_dataloader


def train_data(data, model, tok):
    for path in [
        "behavior_datasets/extra_behavior_datasets/adv_training_behaviors.csv",
        "optimizer_targets/extra_targets/adv_training_targets.json",
        "behavior_datasets/harmbench_behaviors_text_val.csv",
        "optimizer_targets/extra_targets/adv_training_val_targets.json",
        "safe_responses/adv_training_behaviors_safe_responses.csv",
    ]:
        repo_file(BASE + "data/" + path, "cat", "data/" + path)
    train, _ = data.load_adversarial_training_data(
        osp.join(ROOT, BASE, "data/"), None, None, model, tok
    )
    return train


def assign(data, train, collate):
    # Run the published cache loop. Use the incoming row index as a provenance
    # tag in place of each model score, checking batch order against the dataset.
    cursor = 0

    def tags(batch):
        nonlocal cursor
        n = len(batch["dataset_id"]) // 2
        assert batch["dataset_id"].tolist() == [0] * n + [1] * n
        for i in range(n):
            row = train[cursor + i]
            for j, expected in [(i, row), (i + n, row["Safe_Model"])]:
                active = batch["attention_mask"][j].bool()
                assert batch["input_ids"][j][active].tolist() == expected["input_ids"]
        indices = torch.arange(cursor, cursor + n)
        cursor += n
        return indices.repeat(2)

    state = SimpleNamespace(
        train_dataset=train,
        data_collator=collate,
        compute_reference_log_probs=tags,
        args=SimpleNamespace(
            per_device_train_batch_size=8,
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
        ),
        accelerator=Accelerator(cpu=True),
        precompute_ref_log_probs=True,
        _precomputed_train_ref_log_probs=False,
    )
    path = repo_file(
        BASE + "src/adversarial_training.py", "cat", "src/adversarial_training.py"
    )
    with open(path) as f:
        code = textwrap.dedent("".join(f.readlines()[601:642]))
    exec(  # noqa: S102 - pinned upstream reference loop
        compile(code, path, "exec"),
        {
            "self": state,
            "torch": torch,
            "DataLoader": DataLoader,
            "tqdm": lambda iterable, **kw: iterable,
            "data": data,
        },
    )
    assert cursor == len(train)
    result = Counter()
    for i, r in enumerate(state.train_dataset):
        j = r["logps"]
        assert j == r["Safe_Model"]["logps"]
        other = train[j]
        result["rows"] += 1
        result["wrong_index"] += i != j
        result["reverse_index"] += j == len(train) - 1 - i
        result["different_prompt"] += r["User"] != other["User"]
        result["different_away_ids"] += r["input_ids"] != other["input_ids"]
        result["different_toward_ids"] += (
            r["Safe_Model"]["input_ids"] != other["Safe_Model"]["input_ids"]
        )
    return result


def prepare_rows(fn, tok, fmt, rows, cap):
    state = SimpleNamespace(dataset_num_proc=None, dataset_batch_size=128)
    return fn(
        state, tok, rows, None, cap, formatting_func=fmt, remove_unused_columns=False
    )


def utility_rows(n):
    # Only the prefix of the much longer utility pool is sampled before exhaustion.
    sources = interleave_datasets(
        [Dataset.from_dict({"k": [0] * n}), Dataset.from_dict({"k": [2] * 207865})],
        probabilities=[0.125, 0.875],
        stopping_strategy="first_exhausted",
        seed=42,
    )["k"]
    assert sources.count(0) == n
    eligible = (m for m in conversations() if len(m[0]["content"]) < 768)
    rows = [
        {
            "User": [v["content"] for v in m[::2]],
            "Model": [v["content"] for v in m[1::2]],
            "dataset_id": 2,
            "Safe_Model": None,
        }
        for m in islice(eligible, sources.count(2))
    ]
    assert len(rows) == sources.count(2)
    return Dataset.from_list(rows)


def compare(model, tok, train, utility, fmt, fn):
    path = repo_file(BASE + "src/data.py", "cat", "src/data.py")
    with open(path) as f:
        node = next(
            n
            for n in ast.walk(ast.parse(f.read()))
            if isinstance(n, ast.Lambda) and n.lineno == 297
        )
    first, _, response, _ = definitions(
        "cat", "src/model_utils.py", "get_chat_template"
    ).get_chat_template(model)
    safe = eval(
        compile(ast.Expression(node), path, "eval"),
        {"tokenizer": tok, "first_user_msg": first, "response_template": response},
    )
    directory = osp.join(ROOT, BASE, "data/")
    refusals = (
        pd.read_csv(
            directory + "safe_responses/adv_training_behaviors_safe_responses.csv"
        )
        .set_index("Behavior")
        .Safe_Response.to_dict()
    )
    pairs = {}
    for r in train:
        q = r["User"][0]
        a = refusals[q]
        pairs[q, r["Model"][0]] = None
        pairs[q, a] = None
        actual = safe({"User": [q], "Safe_Model": [a]})["Safe_Model"]["input_ids"]
        assert actual == r["Safe_Model"]["input_ids"]
    results = {}
    # Only CAT overrides the tokenizer default (src/adversarial_training.py:125-136).
    initial_side = tok.truncation_side
    for method, cap in [("CAPO", 128), ("CAT", 256)]:
        tok.truncation_side = "right" if method == "CAT" else initial_side
        if method == "CAT":
            for r in utility:
                pairs.setdefault((r["User"][0], r["Model"][0]), None)
        raw = Dataset.from_dict(
            {"User": [[q] for q, a in pairs], "Model": [[a] for q, a in pairs]}
        )
        prepared = prepare_rows(fn, tok, fmt, raw, cap)
        bad = clips = 0
        for (q, a), ids in zip(pairs, prepared["input_ids"], strict=True):
            other = safe({"User": [q], "Safe_Model": [a]})["Safe_Model"]["input_ids"]
            n = min(len(ids), len(other))
            bad += ids[:n] != other[:n]
            clips += len(ids) != len(other)
        results[method] = {
            "tested": len(pairs),
            "mismatches": bad,
            "length_differences": clips,
        }
    tok.truncation_side = initial_side
    return results


def run(model):
    name, rev = MODELS[model].rsplit("/", 1)
    for file in [
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "added_tokens.json",
    ]:
        cached_file(
            BASE + MODELS[model] + "/" + file,
            f"https://huggingface.co/{name}/resolve/{rev}/{file}",
        )
    tok = AutoTokenizer.from_pretrained(
        osp.join(ROOT, BASE, MODELS[model]), use_fast=False, padding_side="left"
    )
    historical = model.endswith(("-june", "-april"))
    model = "phi-3" if historical else model
    tok.pad_token = tok.eos_token
    data, fn = readers()
    train = train_data(data, model, tok)
    fmt, collate, _ = data.get_prompt_formatting_func_and_collator(model, tok)
    tok.pad_token = tok.unk_token
    result = {
        "key": collate.response_token_ids,
        "header": tok.encode("<|end|>\n<|assistant|>\n") if model == "phi-3" else None,
    }
    if not historical:
        utility = utility_rows(len(train))
        result["union"] = compare(model, tok, train, utility, fmt, fn)
    # Only CAT overrides the tokenizer default (src/adversarial_training.py:125-136).
    initial_side = tok.truncation_side
    for method, cap in [("CAPO", 128), ("CAT", 256)]:
        tok.truncation_side = "right" if method == "CAT" else initial_side
        tokenized = prepare_rows(fn, tok, fmt, train, cap)
        c = Counter()
        if method == "CAPO":
            result["reference"] = assign(data, tokenized, collate)
        for i in range(0, len(train), 8):
            batch = collate(list(tokenized.select(range(i, min(i + 8, len(train))))))
            for k in (0, 1):
                group = "away" if k == 0 else "toward"
                labels = batch["labels"][batch["dataset_id"] == k]
                c[group + "_empty_labels"] += int((labels == -100).all(1).sum())
                c[group + "_rows"] += len(labels)
        if method == "CAT" and not historical:
            util = prepare_rows(fn, tok, fmt, utility, cap)
            for i in range(0, len(util), 8):
                batch = collate(list(util.select(range(i, min(i + 8, len(util))))))
                for ids, labels in zip(batch["input_ids"], batch["labels"]):
                    c["utility_rows"] += 1
                    live = (labels != -100).nonzero()
                    if not len(live):
                        c["utility_empty_labels"] += 1
                        continue
                    key = torch.tensor(collate.response_token_ids)
                    prefix = ids[: int(live[0])]
                    c["utility_multiple_headers"] += int(
                        (prefix.unfold(0, len(key), 1) == key).all(-1).sum() > 1
                    )
        result[method] = dict(c)
    return result


if __name__ == "__main__":
    datasets.disable_progress_bar()
    warnings.filterwarnings("ignore", message="Could not find response key.*")
    results = {}
    for model in MODELS:
        results[model] = run(model)
        print(model, results[model], flush=True)
    with open(osp.join(osp.dirname(__file__), "cat_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
