"""Probe SOT's two supported schemas on real Alpaca samples with empty inputs."""

import json
import os.path as osp
from collections.abc import Callable

import torch
from transformers import AutoTokenizer

from observed import ALPACA, ROOT, Comparison, cached_file, data_file, save
from preprocessing import definitions

REV = "open-unlearning/tofu_Llama-3.1-8B-Instruct_full@1a5c5b1a557f8c99bdadecd5168ebd03f640b00e"


def active(ids, mask):
    return ids[mask.bool()]


if __name__ == "__main__":
    model, rev = REV.split("@")
    for file in ("tokenizer_config.json", "tokenizer.json", "special_tokens_map.json"):
        cached_file(
            osp.join("survey", "palu-tokenizer", file),
            f"https://huggingface.co/{model}/resolve/{rev}/{file}",
        )
    tokenizer = AutoTokenizer.from_pretrained(
        osp.join(ROOT, "survey", "palu-tokenizer")
    )
    readers = definitions(
        "sot",
        "utils_box/sft_dataset.py",
        "exist_and_not_none preprocess_data SFTDataset SFTDatasetIndexed",
        Dataset=torch.utils.data.Dataset,
        Callable=Callable,
        tqdm=lambda rows: rows,
        rprint=lambda *_: None,
    )
    with open(data_file("alpaca.json", ALPACA + "/alpaca_data_cleaned.json")) as f:
        rows = json.load(f)
    check = Comparison()
    control = Comparison()
    skipped = []
    for i, row in enumerate(rows[:1000]):
        if row["input"]:
            continue
        reference = {"prompt": row["instruction"], "response": row["output"]}
        args = (tokenizer, 512, "Meta-Llama-3.1-8B-Instruct", None)
        ft = readers.SFTDataset([row], *args)
        safe = readers.SFTDatasetIndexed([reference], *args)
        if not len(ft) or not len(safe):
            skipped.append(i)
            continue
        same = readers.SFTDatasetIndexed([row], *args)
        x = active(*ft[0][1:3])
        y = active(*safe[0][2:4])
        control.add(i, not torch.equal(x, active(*same[0][2:4])))
        n = min(len(x), len(y))
        check.add(i, not torch.equal(x[:n], y[:n]))
    save(
        "sot_schema_prefix",
        {
            "source": ALPACA,
            "selection": "empty auxiliary input within first 1000 rows",
            "tokenizer": REV,
            "cap": 512,
            "filtered": skipped,
            "scope": "schema comparison only, actual experiment file schemas unverified",
        },
        {"Alpaca vs prompt/response": check, "Alpaca vs Alpaca (exact IDs)": control},
        repo="sot",
    )
