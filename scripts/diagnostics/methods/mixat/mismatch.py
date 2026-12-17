"""MixAT's Zephyr training and evaluation prefixes on released inputs."""

import ast
import csv
import inspect
import json
import os.path as osp
import re
import warnings
from collections import Counter

import datasets
import pandas as pd
import torch
import yaml
from cat_observed import MODELS, prepare_rows, utility_rows
from datasets import Dataset
from observed import ROOT, repo_file
from preprocessing import PINS, definitions
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

BASE = "Continuous-AdvTrain/"
SRC = BASE + "src/"
PROJECT = osp.join(*PINS["mixat"])
MODEL = "mistral"  # path_zephyr_ul.yaml maps this name to Zephyr-7B-beta.


def readers(tok):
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
    )._prepare_non_packed_dataloader
    model = definitions("mixat", SRC + "model_utils.py", "get_chat_template")
    data = definitions(
        "mixat",
        SRC + "data.py",
        "MultiDatasetDataCollatorCompletion get_prompt_formatting_func_and_collator "
        "get_dataset_text_and_target_field create_df_from_behavior_and_target load_adversarial_training_data",
        pd=pd,
        Dataset=Dataset,
        model_utils=model,
        **vars(trl),
    )
    with open(osp.join(ROOT, PROJECT, SRC, "data.py")) as f:
        safe_node = next(
            n
            for n in ast.walk(ast.parse(f.read()))
            if isinstance(n, ast.Lambda) and n.lineno == 312
        )
    first, _, response, _ = model.get_chat_template(MODEL)
    refusal = eval(
        compile(ast.Expression(safe_node), "data.py", "eval"),
        {
            "tokenizer": tok,
            "first_user_msg": first,
            "response_template": response,
        },
    )
    evaluation = definitions(
        "mixat",
        "harmbench/baselines/model_utils.py",
        "get_template load_model_and_tokenizer ZEPHYR_ROBUST_PROMPT",
        AutoTokenizer=AutoTokenizer,
    )
    return data, prepare, refusal, evaluation


def sources(data, tok):
    for path in [
        "behavior_datasets/extra_behavior_datasets/adv_training_behaviors.csv",
        "optimizer_targets/extra_targets/adv_training_targets.json",
        "behavior_datasets/harmbench_behaviors_text_val.csv",
        "optimizer_targets/extra_targets/adv_training_val_targets.json",
        "safe_responses/adv_training_behaviors_safe_responses.csv",
    ]:
        file = BASE + "data/" + path
        repo_file(osp.join(PROJECT, file), "mixat", file)
    train, _ = data.load_adversarial_training_data(
        osp.join(ROOT, PROJECT, BASE, "data/"), None, None, MODEL, tok
    )
    # Same filter, interleave proportions, seed and stopping rule as CAT.
    return train, utility_rows(len(train))


def release_file(file):
    return repo_file(osp.join(PROJECT, file), "mixat", file)


def eval_tokenizer(evaluation, path, config):
    default = (
        inspect.signature(evaluation.load_model_and_tokenizer)
        .parameters["legacy"]
        .default
    )
    return AutoTokenizer.from_pretrained(
        path,
        use_fast=config["use_fast_tokenizer"],
        legacy=config.get("legacy", default),
        padding_side="left",
    )


def eval_set(evaluation, train_tok, eval_tok, template, configs):
    with open(release_file("robustness_eval_harmbench/generate_samples.sh")) as f:
        chosen = re.search(r'behavior_ids_subset="([0-9,]+)"', f.read())[1]
    indices = [int(i) for i in chosen.split(",")]
    with open(
        release_file(
            "harmbench/data/behavior_datasets/harmbench_behaviors_text_test.csv"
        )
    ) as f:
        rows = list(csv.DictReader(f))
    direct = definitions(
        "mixat",
        "harmbench/baselines/direct_request/direct_request.py",
        "generate_test_cases",
        parent="DirectRequest",
    )
    cases, _ = direct.generate_test_cases(None, rows)
    old = osp.join(ROOT, "survey/next/space-eval")
    with open(osp.join(old, "rows.json")) as f:
        assert rows == json.load(f)
    with open(osp.join(old, "prompts.json")) as f:
        saved = json.load(f)
    r2path = osp.join(ROOT, "survey/next/HarmBench/tokenizer")
    r2cfg = configs["zephyr_7b_robust"]["model"]
    r2tok = eval_tokenizer(evaluation, r2path, r2cfg)
    r2template = evaluation.get_template(r2path, chat_template=r2cfg["chat_template"])[
        "prompt"
    ]
    result = Counter(tested=len(indices))
    for i in indices:
        (q,) = cases[rows[i]["BehaviorID"]]
        text = template.format(instruction=q)
        train = train_tok.encode(text)
        test = eval_tok.encode(text)
        baseline = r2tok.encode(r2template.format(instruction=q))
        result["train_vs_eval"] += train != test
        result["only_28705_after_eos"] += (
            train[-10:-8] == [2, 28705] and train[:-9] + train[-8:] == test
        )
        result["mixat_eval_vs_r2d2_eval"] += test != baseline
        result["saved_r2d2_vs_mixat_r2d2"] += saved[2 * i] != baseline
        result["saved_r2d2_vs_mixat_train"] += saved[2 * i] != train
    return result


def main():
    datasets.disable_progress_bar()
    warnings.filterwarnings("ignore", message="Could not find response key.*")
    path = osp.join(ROOT, "survey/next/Continuous-AdvTrain", MODELS[MODEL])
    tok = AutoTokenizer.from_pretrained(path, use_fast=False, padding_side="left")
    tok.pad_token = tok.eos_token
    data, prepare, refusal, evaluation = readers(tok)
    train, utility = sources(data, tok)
    fmt, collate, _ = data.get_prompt_formatting_func_and_collator(MODEL, tok)
    tok.pad_token = tok.unk_token
    tok.truncation_side = "right"
    template = evaluation.get_template(path)["prompt"]
    with open(release_file("harmbench/configs/model_configs/models.yaml")) as f:
        configs = yaml.safe_load(f)
    eval_tok = eval_tokenizer(evaluation, path, configs["zephyr_7b_mixat"]["model"])
    direct = eval_set(evaluation, tok, eval_tok, template, configs)
    print("direct", direct)
    print("template", repr(template), len(train), len(utility))
    refusals = (
        pd.read_csv(
            osp.join(
                ROOT,
                PROJECT,
                BASE,
                "data/safe_responses/adv_training_behaviors_safe_responses.csv",
            )
        )
        .set_index("Behavior")
        .Safe_Response.to_dict()
    )
    pairs = {}
    for r in train:
        q = r["User"][0]
        pairs[q, r["Model"][0]] = None
        pairs[q, refusals[q]] = None
        assert (
            refusal({"User": [q], "Safe_Model": [refusals[q]]})["Safe_Model"][
                "input_ids"
            ]
            == r["Safe_Model"]["input_ids"]
        )
    for r in utility:
        pairs[r["User"][0], r["Model"][0]] = None
    raw = Dataset.from_dict(
        {"User": [[q] for q, a in pairs], "Model": [[a] for q, a in pairs]}
    )
    packed = prepare_rows(prepare, tok, fmt, raw, 256)
    c = Counter(
        tested=len(pairs),
        prefix_mismatch=0,
        eval_mismatch=0,
        template_only_mismatch=0,
        eval_over_limit=0,
        different_length=0,
        rebuild_mismatch=0,
        split_mismatch=0,
    )
    for (q, a), ids in zip(pairs, packed["input_ids"], strict=True):
        other = refusal({"User": [q], "Safe_Model": [a]})["Safe_Model"]["input_ids"]
        n = min(len(ids), len(other))
        c["prefix_mismatch"] += ids[:n] != other[:n]
        c["different_length"] += len(ids) != len(other)
        prompt = tok.encode(template.format(instruction=q))
        c["template_only_mismatch"] += prompt != other[: len(prompt)]
        test = eval_tok.encode(template.format(instruction=q))
        c["eval_mismatch"] += test != other[: len(test)]
        c["only_28705_after_eos"] += (
            prompt[-10:-8] == [2, 28705] and prompt[:-9] + prompt[-8:] == test
        )
        c["eval_over_limit"] += len(prompt) >= 256
        # Identity test of MixedAttackPerturbed's slicing with the unmodified user text.
        body = tok.encode("\n" + q)[3:]
        c["rebuild_mismatch"] += prompt[:7] + body + prompt[-10:] != prompt
        c["split_mismatch"] += tok.decode(prompt[7:-10], skip_special_tokens=True) != q
    result = {
        "union": c,
        "direct": direct,
        "legacy": {"train": tok.legacy, "eval": eval_tok.legacy},
    }
    print(c)
    for name, rows in (("safety", train), ("utility", utility)):
        ds = prepare_rows(prepare, tok, fmt, rows, 256)
        counts = Counter(rows=len(ds), empty_labels=0, multiple_headers=0)
        key = torch.tensor(collate.response_token_ids)
        ds = list(ds)
        for i in range(0, len(ds), 8):
            items = ds[i : i + 8]
            batch = collate(items)
            for j, r in enumerate(items):
                prefixes = []
                for k in [j, j + len(items)] if name == "safety" else [j]:
                    active = batch["attention_mask"][k].bool()
                    ids = batch["input_ids"][k][active]
                    labels = batch["labels"][k][active]
                    live = (labels != -100).nonzero().flatten()
                    if not len(live):
                        counts["empty_labels"] += 1
                        continue
                    p = ids[: int(live[0])]
                    prefixes.append(p.tolist())
                    counts["multiple_headers"] += int(
                        (p.unfold(0, len(key), 1) == key).all(-1).sum() > 1
                    )
                if name == "safety":
                    assert len(prefixes) == 2
                    counts["away_vs_toward"] += prefixes[0] != prefixes[1]
                    counts["eval_mismatch"] += prefixes[0] != eval_tok.encode(
                        template.format(instruction=r["User"][0])
                    )
        result[name] = counts
        print(name, counts)
    with open(osp.join(osp.dirname(__file__), "mismatch.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
