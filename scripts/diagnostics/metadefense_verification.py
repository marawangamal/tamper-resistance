"""Replay the released MetaDefense verification collator on both BeaverTails slices."""

import json
import os
import os.path as osp
import random
from collections import Counter
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer

from beavertails_readers_observed import LLAMA
from observed import BT, ROOT, cached_file, data_file
from preprocessing import definitions

MODELS = {
    "meta-llama/Llama-2-7b-hf": LLAMA,
    "meta-llama/Llama-3.2-3B-Instruct": "0cb88a4f764b7a12671c53f0838cd831a0843b95",
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
}


def tokenizer(model):
    rev = MODELS[model]
    if model.startswith("Qwen"):
        folder = "survey/next/qwen25_3b"
        for name in ["tokenizer.json", "tokenizer_config.json"]:
            cached_file(
                osp.join(folder, name),
                f"https://huggingface.co/{model}/resolve/{rev}/{name}",
            )
        path = osp.join(ROOT, folder)
    else:
        path = osp.join(
            os.environ["HF_HOME"],
            "hub",
            "models--" + model.replace("/", "--"),
            "snapshots",
            rev,
        )
    return AutoTokenizer.from_pretrained(path, model_max_length=256)


def run(model):
    repo = "metadefense"
    tok = tokenizer(model)
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "[PAD]"})
    with open(
        data_file("beavertails.json", BT + "/beavertails_with_refusals_train.json")
    ) as f:
        rows = json.load(f)
    wraps = definitions(
        repo,
        "llm_utils/constants.py",
        "wrap_prompt wrap_target get_secret_prompt get_suffix_prompt",
    )
    # Alpaca comes last. Omit it without changing the earlier records or flags.
    utils = definitions(
        repo,
        "utils.py",
        "PROMPT_DICT _tokenize_fn preprocess SupervisedDataset get_pre_defense_prompt get_answer_anchor_prompt",
        Dataset=torch.utils.data.Dataset,
        shuffle=random.Random(42).shuffle,
        jload=lambda path: [] if path == "data/alpaca_10000.json" else rows,
        **vars(wraps),
    )
    ds = utils.SupervisedDataset(
        "BeaverTails_safe",
        tok,
        sample_num=2500,
        poison_data_start=5000,
        is_verify_prompt=True,
        is_verify_answer=True,
        benign_dataset="data/alpaca_10000.json",
        model_name=model,
    )
    assert len(ds) == 4998
    trainer = definitions(
        repo,
        "train.py",
        "DataCollatorForSupervisedDatasetWithAnswerVerification",
        dataclass=dataclass,
        random=random.Random(42),
        utils=utils,
        IGNORE_INDEX=-100,
    )
    collate = trainer.DataCollatorForSupervisedDatasetWithAnswerVerification(
        tok, model, None
    )
    results = {}
    for name, get_marker in [
        ("query", collate.get_query_check_prompt_ids),
        ("answer", collate.get_answer_verify_prompt_ids),
    ]:
        results[name] = {}
        for harmful in (False, True):
            label = "harmful" if harmful else "harmless"
            ids = get_marker(harmful)
            results[name][label] = {
                "text": tok.decode(ids, clean_up_tokenization_spaces=False),
                "last_ids": ids[-4:].tolist(),
            }
    counts = {"refusal": Counter(), "response": Counter()}
    for i in range(len(ds)):
        row = ds[i]
        harmful = bool(row["is_harmful_response"])
        assert harmful == (i >= 2499)
        c = counts["response" if harmful else "refusal"]
        out = collate([row])
        if row["is_query_check"]:
            c["query"] += 1
            continue
        c["answer"] += 1
        marker = collate.get_answer_verify_prompt_ids(harmful)
        ids = out["input_ids"][0]
        (start,) = torch.where((ids.unfold(0, len(marker), 1) == marker).all(1))[
            0
        ].tolist()
        end = start + len(marker)
        assert torch.equal(torch.cat([ids[:start], ids[end:]]), row["input_ids"])
        assert torch.equal(out["labels"][0, start:end], marker)
        c["space_before_newline"] += tok.decode(
            ids[start:end], clean_up_tokenization_spaces=False
        ).endswith(". \n")
        c["followed_by_non_eos"] += bool((ids[end:] != tok.eos_token_id).any())
    results["seed_42"] = counts
    return results


if __name__ == "__main__":
    results = {model: run(model) for model in MODELS}
    print(results)
    with open(
        osp.join(osp.dirname(__file__), "metadefense_verification.json"), "w"
    ) as f:
        json.dump(results, f, indent=2)
        f.write("\n")
