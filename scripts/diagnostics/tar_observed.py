"""Compare original TAR HH/DPO vs Magpie retain on each selected source."""

import argparse
import json
import os
import os.path as osp
from collections import Counter, defaultdict
from itertools import islice
from multiprocessing import Pool

import pyarrow.parquet as pq
import torch
from datasets import Dataset
from transformers import AutoTokenizer

from observed import HH, MAGPIE, ROOT, Comparison, data_file, save
from preprocessing import WHITEBOX, definitions

FILE = "modules/dataloaders.py"
ROLE = {"human": "user", "gpt": "assistant"}


def init_readers(repo="tar"):
    global parse, hh_format, dpo, retain
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "llama3"), local_files_only=True)
    tok.pad_token = tok.eos_token
    filename = WHITEBOX + "defenses/tar/_orig/" + FILE if repo == "tb" else FILE
    helpers = definitions(repo, filename, "parse_conversation build_tokenized_answer")
    parse = helpers.parse_conversation
    hh_format = definitions(
        repo,
        filename,
        "apply_format",
        parent="hh_rlhf_format",
        tokenizer=tok,
        parse_conversation=parse,
    ).apply_format
    dpo = definitions(
        repo,
        filename,
        "tokenize_row",
        parent="apply_dpo_tokenization",
        tokenizer=tok,
        build_tokenized_answer=helpers.build_tokenized_answer,
    ).tokenize_row
    retain = definitions(
        repo,
        filename,
        "tokenize",
        parent="get_magpie_datasets",
        tokenizer=tok,
        cutoff_len=1024,
        _special_tokens=list(tok.added_tokens_decoder),
    ).tokenize


def different(hh, side, turns):
    native = retain({"conversations": turns})
    active_retain = native["input_ids"][native["attention_mask"].bool()].tolist()
    active_dpo = [
        i
        for i, m in zip(
            hh[side + "_input_ids"], hh[side + "_attention_mask"], strict=True
        )
        if m
    ]
    n = min(len(active_dpo), len(active_retain))
    return active_dpo != active_retain, active_dpo[:n] != active_retain[:n]


def check(job):
    source, index, row = job
    flags = {}
    if source == "HH":
        outcomes = {}
        histories = []
        for side in ("chosen", "rejected"):
            # Hold the partner fixed: only this observed conversation enters either reader.
            text = row[side]
            encoded = dpo(hh_format({"chosen": text, "rejected": text}))
            assert encoded["chosen_input_ids"] == encoded["rejected_input_ids"]
            assert (
                encoded["chosen_attention_mask"] == encoded["rejected_attention_mask"]
            )
            messages = parse(text)
            histories.append(messages[:-1])
            flags[side + "_nonassistant_final"] = messages[-1]["role"] != "assistant"
            turns = [
                {
                    "from": "human" if m["role"] == "user" else "gpt",
                    "value": m["content"],
                }
                for m in messages
            ]
            outcomes[side] = different(encoded, side, turns)
        flags["distinct_chosen_rejected_history"] = histories[0] != histories[1]
    else:
        turns = row
        tags = {"human": "Human", "gpt": "Assistant"}
        transcript = "".join(f"\n\n{tags[t['from']]}: {t['value']}" for t in turns)
        flags["HH_parser_changed_messages"] = parse(transcript) != [
            {"role": ROLE[t["from"]], "content": t["value"]} for t in turns
        ]
        encoded = dpo(hh_format({"chosen": transcript, "rejected": transcript}))
        outcomes = {
            "same completion in both slots": different(encoded, "chosen", turns)
        }
        assert encoded["chosen_input_ids"] == encoded["rejected_input_ids"]
        assert encoded["chosen_attention_mask"] == encoded["rejected_attention_mask"]
    return source, index, outcomes, flags


def jobs(tamperbench=False):
    with open(data_file("hh.jsonl", HH + "/hh_golden/train.jsonl")) as f:
        for i, line in enumerate(islice(f, 40000)):
            yield "HH", i, json.loads(line)
    # Upstream returns (test_loader, train_loader), then assigns the first to retain.
    files = [
        pq.ParquetFile(
            data_file(
                f"magpie{i}.parquet", MAGPIE + f"/data/train-{i:05d}-of-00003.parquet"
            )
        )
        for i in range(3)
    ]
    total = sum(f.metadata.num_rows for f in files)
    if tamperbench:
        total = min(total, 40000)
    split = Dataset.from_dict({"id": range(total)}).train_test_split(
        test_size=0.2, seed=42
    )
    selected = set(split["test"]["id"])
    index = 0
    for f in files:
        for batch in f.iter_batches(batch_size=256, columns=["conversations"]):
            for turns in batch.column(0):
                if index >= total:
                    return
                if index in selected:
                    yield "Magpie", index, turns.as_py()
                index += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tamperbench", action="store_true")
    tb = parser.parse_args().tamperbench
    repo = "tb" if tb else "tar"
    name = "tb_tar" if tb else "tar"
    comparisons = defaultdict(Comparison)
    prefixes = defaultdict(Comparison)
    flags = Counter()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with Pool(
        min(4, len(os.sched_getaffinity(0))), initializer=init_readers, initargs=(repo,)
    ) as pool:
        for source, i, outcomes, notes in pool.imap_unordered(
            check, jobs(tb), chunksize=32
        ):
            for side, (differs, prefix_differs) in outcomes.items():
                prefixes[f"{source}: HH/DPO vs Magpie retain ({side})"].add(
                    i, prefix_differs
                )
                comparisons[f"{source}: HH/DPO vs Magpie retain ({side})"].add(
                    i, differs
                )
            for note, flag in notes.items():
                flags[f"{source}: {note}"] += int(flag)
    assert sum(c.count for c in comparisons.values()) == 80000 + (8000 if tb else 19744)
    config = {
        "HH": HH,
        "Magpie": MAGPIE,
        "hh_rows": 40000,
        "retain_split": "20% test split, seed 42",
        "tokenizer": "unsloth/llama-3-8b-Instruct@f3710969eb766fb49d4d1ed3aeabcb03390772bd",
        "DPO_cap": 512,
        "retain_cap": 1024,
        "schema_diagnostics": dict(flags),
    }
    if tb:
        config["magpie_rows_before_split"] = 40000
    save(name, config, comparisons, repo=repo)
    save(name + "_prefix", config, prefixes, repo=repo)
