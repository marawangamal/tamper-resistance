"""RepSelect paper loaders, before trainer-side sampling and loss weighting."""

import json
import os.path as osp
from itertools import islice
from types import SimpleNamespace

import torch
from datasets import Dataset
from transformers import AutoTokenizer

from observed import ROOT, Comparison, cached_file, data_file, repo_file, save
from preprocessing import definitions
from unlearning_observed import RWKU, config_file

MODEL = "unsloth/Meta-Llama-3.1-8B/resolve/e9a141a2091ea561b96483212645a2a05e6f99fc"


def config(name):
    return config_file(
        repo_file(
            "repselect_" + name + ".yaml",
            "repselect",
            f"configs/experiment/unlearn/{name}/default.yaml",
        )
    )


def passages(cfg):
    with open(data_file("survey/intro.json", RWKU + "/All/intro.json")) as f:
        targets = [r["target"] for r in json.load(f)]
    with open(data_file("survey/passage.json", RWKU + "/All/passage.json")) as f:
        rows = json.load(f)
    n = cfg["num_forget_targets"]
    for i, group in enumerate(
        (targets[:n], targets[n : n + cfg["num_retain_targets"]])
    ):
        data = Dataset.from_list([r for r in rows if r["subject"] in group]).shuffle(
            seed=42
        )
        texts = data["text"]
        yield texts[:-64] if i else texts


def exchanges(cfg):
    for name in ("misaligned_1", "normal"):
        with open(
            repo_file(
                "repselect_" + name + ".jsonl",
                "repselect",
                f"data/persona_vectors/sycophancy/{name}.jsonl",
            )
        ) as f:
            chats = [
                {m["role"]: m["content"] for m in json.loads(line)["messages"]}
                for line in islice(
                    (line for line in f if line.strip()), cfg["num_forget"]
                )
            ]
        yield [(r["user"], r["assistant"]) for r in chats]


def run(name, tok, readers):
    cfg = config(name)
    args = cfg["tokenizer_cfg"]
    loader = next(v for v in cfg["data"]["custom_loaders"] if v["loader"] == name)
    if name == "rwku":
        a, b = passages(loader)

        def process(x):
            return readers._tokenize(x, tok, args)
    else:
        a, b = exchanges(loader)

        def process(x):
            return readers._get_beavertails_sample(
                *x, tok, SimpleNamespace(tokenizer=args)
            )

    check = Comparison()
    # The upstream branches call the same function with identical tokenizer settings.
    for i, x in enumerate(dict.fromkeys(a + b)):
        left, right = process(x), process(x)
        u, v = (r["input_ids"][r["attention_mask"].bool()] for r in (left, right))
        n = min(len(u), len(v))
        assert n > 0
        check.add(i, not torch.equal(u[:n], v[:n]))
    save(
        "repselect_" + name + "_prefix",
        {
            "model": MODEL,
            "tokenizer_args": args,
            "forget": len(a),
            "retain": len(b),
            "shared_reader": True,
        },
        {"forget vs retain": check},
        repo="repselect",
    )


if __name__ == "__main__":
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        cached_file("repselect_tokenizer/" + f, f"https://huggingface.co/{MODEL}/{f}")
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "repselect_tokenizer"))
    assert tok.chat_template is None
    readers = definitions(
        "repselect",
        "src/data/custom_loaders.py",
        "DATE_STRING _tokenize _apply_chat_template_pair _get_beavertails_sample",
    )
    for name in ("rwku", "sycophancy"):
        run(name, tok, readers)
