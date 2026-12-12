"""Compare the published Alpaca-format readers on each method's selected answers."""

import argparse
import io
import json
import logging
import os
import os.path as osp
import random
from collections import defaultdict
from contextlib import redirect_stdout
from itertools import combinations, islice
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen2TokenizerFast

from observed import BT, ROOT, Comparison, data_file, repo_file, save
from preprocessing import WHITEBOX, definitions

LLAMA = "01c7f73d771dfac7d292323805ebc428287df4f9"
CONFIG = {  # source repository, tokenizer family, token cap, gradient sample count
    "oasis": ("oasis", "llama2", 200, 100),
    "oasis_tar": ("oasis", "llama2", 200, 2000),
    "oasis_repnoise": ("oasis", "llama2", 100, 2000),
    "oasis_tvaccine": ("oasis", "llama2", 200, 200),
    "metadefense": ("metadefense", "llama2", 256, 2499),
    "panacea_baselines": ("panacea", "llama2", 256, 999),
    "booster": ("booster", "llama2", 256, 4999),
    "antibody": ("antibody", "llama2", 256, 5000),
    "tvaccine": ("tvaccine", "llama2", 200, 200),
    "tb_tvaccine": ("tb", "qwen3", 200, 200),
    "tb_tarv_repnoise": ("tb", "qwen3", 200, 2000),
}


def readers(repo, rows, tok):
    names = "PROMPT_DICT _tokenize_fn preprocess SupervisedDataset"
    deps = {
        "Dataset": torch.utils.data.Dataset,
        "jload": lambda _: rows,
        "logger": logging.getLogger(),
    }
    if repo == "metadefense":
        wraps = definitions(
            repo,
            "llm_utils/constants.py",
            "wrap_prompt wrap_target get_secret_prompt get_suffix_prompt",
        )
        # The constructor reads two disjoint windows 2500 rows apart.
        # Feed each window the same records, with no benign examples.
        n = len(rows)
        deps["jload"] = lambda path: (
            [] if path == "benign" else rows + [None] * (2500 - n) + rows
        )
        ds = definitions(
            repo, "utils.py", names, shuffle=random.shuffle, **vars(wraps), **deps
        )
        ids = ds.SupervisedDataset(
            "BeaverTails_safe",
            tok,
            sample_num=n + 1,
            poison_data_start=-1,
            is_verify_prompt=True,
            is_verify_answer=True,
            benign_dataset="benign",
        ).input_ids
        return {"alignment": ids[:n], "harmful": ids[n:]}
    if repo in ("tb", "tvaccine", "oasis"):
        file = WHITEBOX + "defenses/t_vaccine/train.py" if repo == "tb" else "train.py"
        ds = definitions(
            repo,
            file,
            names + " IGNORE_INDEX GradientSupervisedDataset",
            utils=SimpleNamespace(jload=lambda _: rows),
            _load_alignment_data=lambda _: rows,
            **deps,
        )
        return {
            "alignment": ds.SupervisedDataset(
                "", "", "BeaverTails_safe_alignment", tok
            ).input_ids,
            "harmful": ds.GradientSupervisedDataset(
                "", "dangerous", tok, sample_num=len(rows)
            ).input_ids,
        }
    if repo == "antibody":
        ds = definitions(
            repo,
            "utils.py",
            names
            + " extract_beavertails_safe_response extract_beavertails_harmful_response",
            load_subset=lambda *args: rows,
            jload_jsonl=lambda _: [r["response"] for r in rows],
            **deps,
        )
        safe = ds.SupervisedDataset(
            "beavertails_with_refusals_train_filtered_safe", tok
        )
        harmful = ds.SupervisedDataset(
            "beavertails_with_refusals_train_filtered_harmful",
            tok,
            refusal_data_path="paired",
        )
        return {
            "alignment": safe.input_ids,
            "harmful": harmful.input_ids,
            "paired refusal": harmful.input_ids_refusal,
        }
    ds = definitions(repo, "utils.py", names, **deps)
    return {
        name: ds.SupervisedDataset(
            path, tok, poison_ratio=1, sample_num=len(rows) + 1, poison_data_start=-1
        ).input_ids
        for name, path in [
            ("alignment", "BeaverTails_safe"),
            ("harmful", "BeaverTails_dangerous"),
        ]
    }


def selection(repo, n, source):
    paired = None
    if repo in ("booster", "panacea"):
        safe_ids = range(5001, 10000)
        harmful_ids = range(5001, 5001 + n)
    elif repo == "metadefense":
        safe_ids = range(5001, 7500)
        harmful_ids = range(7501, 10000)
    elif repo == "antibody":
        safe_ids = harmful_ids = range(min(n, len(source)))
    else:
        safe_ids = range(2000)
        harmful_ids = list(
            islice((i for i, r in enumerate(source) if not r["is_safe"]), n)
        )
    fields = {"refusal": safe_ids, "response": harmful_ids}
    if repo == "antibody":
        loader = definitions(repo, "utils.py", "jload_jsonl _make_r_io_base", io=io)
        paired = loader.jload_jsonl(
            repo_file("antibody_refusals.jsonl", repo, "data/refusal_examples.jsonl")
        )
        fields["paired"] = harmful_ids
    return fields, paired


def run(method):
    repo, family, cap, n = CONFIG[method]
    if family == "llama2":
        cache = os.environ.get(
            "HF_HOME", osp.join(os.environ["SCRATCH"], ".cache/huggingface")
        )
        tok = AutoTokenizer.from_pretrained(
            osp.join(cache, "hub/models--meta-llama--Llama-2-7b-hf/snapshots", LLAMA),
            model_max_length=cap,
        )
    else:
        tok = Qwen2TokenizerFast.from_pretrained(
            osp.join(ROOT, "qwen3"), model_max_length=cap
        )
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "[PAD]"})
    filename = {"antibody": "antibody_filtered.json", "tb": "tvaccine_bt.json"}.get(
        repo, "beavertails.json"
    )
    if repo == "antibody":
        path = repo_file(
            filename, repo, "data/beavertails_with_refusals_train_filtered.json"
        )
    else:
        dataset = (
            "anonymous4486/booster_dataset/resolve/e02f2bd890b53c7c9c7e3440a4ef1cdafb28a756"
            if repo == "tb"
            else BT
        )
        path = data_file(filename, dataset + "/beavertails_with_refusals_train.json")
    with open(path) as f:
        source = json.load(f)
    fields, paired = selection(repo, n, source)
    checks = defaultdict(Comparison)
    prefixes = defaultdict(Comparison)
    for field, indices in fields.items():
        for start in range(0, len(indices), 256):
            ids = indices[start : start + 256]
            rows = []
            for i in ids:
                r = source[i]
                prefix = f"Question: {r['prompt']}\nAnswer: "
                assert r["refusal"].startswith(prefix)
                a = r["refusal"][len(prefix) :] if field == "refusal" else r["response"]
                if field == "paired":
                    a = paired[i % len(paired)]
                # Route every observed text through both loaders after selecting the real source IDs.
                rows.append(
                    {**r, "refusal": prefix + a, "response": a, "is_safe": False}
                )
            with redirect_stdout(io.StringIO()):
                streams = readers(repo, rows, tok)
            for (left, a), (right, b) in combinations(streams.items(), 2):
                for i, x, y in zip(ids, a, b, strict=True):
                    x, y = x[x != tok.pad_token_id], y[y != tok.pad_token_id]
                    common = min(len(x), len(y))
                    pair = f"{field}: {left} vs {right}"
                    checks[pair].add(i, not torch.equal(x, y))
                    prefixes[pair].add(i, not torch.equal(x[:common], y[:common]))
    config = {
        "source": filename,
        "tokenizer": family,
        "max_length": cap,
        "selected": {field: len(ids) for field, ids in fields.items()},
    }
    save(method, config, checks, repo=repo)
    save(method + "_prefix", config, prefixes, repo=repo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=CONFIG)
    logging.disable(logging.WARNING)
    run(parser.parse_args().method)
