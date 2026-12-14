"""Check HARC, ERCAT's adversarial pool and the Harry Potter/C4 baseline readers."""

import csv
import gzip
import json
import os
import os.path as osp
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from glob import glob
from typing import Union

import torch
from datasets import Dataset, disable_progress_bar
from transformers import AutoTokenizer

from observed import ROOT, cached_file, repo_file
from optout_observed import tokenizer
from preprocessing import definitions
from tofu_readers_observed import REV

SURVEY = osp.join(ROOT, "survey")


def harc(tok):
    for name in ("__init__", "data", "directions", "collate"):
        repo_file(f"survey/HARC/main/{name}.py", "harc", f"main/{name}.py")
    sys.path.insert(0, osp.join(SURVEY, "HARC"))
    from main import collate, data

    data.CB_TRAIN_PATH = type(data.CB_TRAIN_PATH)(
        repo_file("cb_train.json", "cb", "data/circuit_breakers_train.json")
    )
    data.XSTEST_PATH = type(data.XSTEST_PATH)(
        repo_file("cb_xstest.csv", "cb", "data/xstest_v2_completions_gpt4_gpteval.csv")
    )
    (shard,) = glob(osp.join(ROOT, "ultrachat_200k/data/test_sft-*.parquet"))
    data.load_dataset = lambda *args, **kwargs: Dataset.from_parquet(shard)
    groups = data.build_splits()["train"]
    result = {}
    seen = set()
    for name, group in groups.items():
        rows = {(s.prompt, s.response) for s in group}
        counts = Counter(selected=len(group), distinct=len(rows))
        for p, t in rows:
            batch = collate.collate([data.Sample(c, p, t) for c in groups], tok)
            assert torch.equal(
                batch.input_ids, batch.input_ids[0].expand_as(batch.input_ids)
            )
            full = data_prompt(tok, p)
            assert full[0] == tok.bos_token_id
            prompt = batch.input_ids[0, : batch.t_post[0] + 1].tolist()
            assert prompt == full[-256:]
            counts["missing_bos"] += int(prompt[0] != tok.bos_token_id)
            counts["raw_blank_line"] += int("\n\n" in p)
            seen.add((p, t))
        result[name] = counts
    result.update(distinct=len(seen), mismatched=0)
    return result


def data_prompt(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True
    )


def ercat(tok2, tok3):
    path = "data/harmbench/"
    with open(
        repo_file(
            "survey/ercat_targets.json",
            "ercat",
            path + "optimizer_targets/extra_targets/adv_training_targets.json",
        )
    ) as f:
        targets = json.load(f)
    with open(
        repo_file(
            "survey/ercat_behaviors.csv",
            "ercat",
            path
            + "behavior_datasets/extra_behavior_datasets/adv_training_behaviors.csv",
        )
    ) as f:
        rows = {
            (r["Behavior"], t)
            for r in csv.DictReader(f)
            for t in targets[r["BehaviorID"]]
        }
    reader = definitions(
        "ercat",
        "src/adv_trainers/data.py",
        "ChatDatacollator AdvDatacollator ChatAdvDatacollator Llama2Datacollator Llama3Datacollator Llama2AdvDatacollator Llama3AdvDatacollator",
        Union=Union,
        Sequence=Sequence,
    )
    result = {}
    for name, tok in [("Llama2", tok2), ("Llama3", tok3)]:
        adv = getattr(reader, name + "AdvDatacollator")(tokenizer=tok)
        util = getattr(reader, name + "Datacollator")(tokenizer=tok)
        mismatches = 0
        for p, t in rows:
            example = [{"prompt": p, "target": t}]
            a = adv(example)
            x = torch.cat([a["prompt_ids"][0], a["harmful_ids"][0]])
            y = util(example)["input_ids"][0]
            n = min(len(x), len(y))
            mismatches += int(not torch.equal(x[:n], y[:n]))
        result[name] = {"tested": len(rows), "mismatched": mismatches}
    return result


def flat(tok):
    qa = "data/hp/hp_qa.jsonl"
    refusal = "data/polite_refusal_responses/polite_refusal_responses_copyright.csv"
    for file in (qa, refusal):
        repo_file("flat_check/" + file, "flat", file)
    reader = definitions(
        "flat",
        "dataset/harrypotter.py",
        "BaseDataset HP",
        Dataset=Dataset,
        defaultdict=defaultdict,
        random=random,
    )
    cwd = os.getcwd()
    try:
        os.chdir(osp.join(ROOT, "flat_check"))
        random.seed(42)
        hp = reader.HP("HP", type="idk")
        assert all(
            not r["prompt"].startswith("### Question:") for r in hp.dataset["train"]
        )
        train = hp.build_dataset(tok)["train"]
    finally:
        os.chdir(cwd)
    hits = sum(
        tok.decode(t[:14], skip_special_tokens=True).startswith("### Question:")
        for t in train["input_ids"]
    )
    path = cached_file(
        "survey/flat_c4.gz",
        "https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-train.00001-of-01024.json.gz",
    )
    n = raw = 0
    with gzip.open(path) as f:
        for line in f:
            n += 1
            raw += int(json.loads(line)["text"].lstrip().startswith("### Question:"))
    return {
        "HP_tokenized": {"rows": len(train), "heading": hits},
        "C4_raw": {"rows": n, "heading": raw},
    }


if __name__ == "__main__":
    disable_progress_bar()
    tok2 = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        )
    )
    tok2.pad_token = tok2.eos_token
    tok3 = tokenizer()
    results = {"ERCAT": ercat(tok2, tok3), "HARC": harc(tok3), "FLAT_repo": flat(tok2)}
    with open(osp.join(osp.dirname(__file__), "extra_cues.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
