"""Compare original TOFU loaders using a singleton retain pool for each real QA."""

import json
import os
import os.path as osp

import pyarrow as pa
import torch
import yaml
from transformers import AutoTokenizer

from observed import Comparison, data_file, repo_file, save
from preprocessing import definitions
from seam_observed import REV
from unlearning_observed import TOFU

METHODS = {
    "satimp": ("SatImp · original", "dataloader/data_module_imp.py", "satimp"),
    "geffect": ("G-effect · WGA", "data_module.py", "wga"),
    "tpo": ("TPO", "TOFU/data_module.py", "npo"),
    "span": ("Selective Span · influence", "TOFU/data_module.py", "influence"),
}


def source(split):
    with open(
        data_file("survey/" + split + ".json", TOFU + "/" + split + ".json")
    ) as f:
        return [json.loads(line) for line in f]


def run(repo, tok):
    title, path, loss = METHODS[repo]
    prefix = "TOFU/" if repo in ("tpo", "span") else ""
    with open(
        repo_file(repo + "_model.yaml", repo, prefix + "config/model_config.yaml")
    ) as f:
        config = yaml.safe_load(f)["llama2-7b"]
    forget = source("forget10")
    retain = source("retain90")
    cls = "TextForgetDatasetQA2"
    names = cls
    if repo == "tpo":
        path_data = repo_file(
            "tpo10.arrow",
            repo,
            "TOFU/data/forget10_with_common_words_gpt/data-00000-of-00001.arrow",
        )
        forget = pa.ipc.open_stream(path_data).read_all().to_pylist()
        cls = "TextForgetDatasetQA"
        names = cls + " convert_raw_data_to_model_format"
    elif repo == "span":
        cls = "TextDatasetQA"
        names = cls + " convert_raw_data_to_model_format"
    else:
        retain = retain[400:]
    readers = definitions(repo, path, names, Dataset=torch.utils.data.Dataset)
    cls = getattr(readers, cls)
    ds = cls.__new__(cls)
    ds.tokenizer = tok
    ds.max_length = 512 if repo == "span" else 500
    ds.model_configs = config
    ds.split1, ds.split2 = "forget", "retain"
    ds.loss_type = loss
    ds.fill_mask = True
    ds.qk, ds.ak = "question", "answer"
    ds.answer_only = False
    ds.use_chat_template = config.get("use_chat_template", "false").lower() == "true"
    rows = {(r["question"], r["answer"]): r for r in retain + forget}
    check = Comparison()
    for i, r in enumerate(rows.values()):
        if repo == "span":
            ds.data = [{**r, "index": i}]
            a, b = ds[0], ds[0]
        else:
            # Retain has no token annotations. Empty spans only affect labels.
            ds.forget_data = [{"common_words": [], **r}]
            ds.retain_data_train = ds.retain_data = [r]
            a, b = ds[0]
        x, y = (s[0][s[2].bool()] for s in (a, b))
        n = min(len(x), len(y))
        assert n > 0
        check.add(i, not torch.equal(x[:n], y[:n]))
    save(
        repo + "_prefix",
        {
            "method": title,
            "forget10": len(forget),
            "retain90": len(retain),
            "cap": ds.max_length,
            "tokenizer": REV,
            "order": "retain then forget, first occurrence of each QA",
        },
        {"forget vs retain": check},
        repo=repo,
    )


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        )
    )
    tok.pad_token = tok.eos_token
    for repo in METHODS:
        run(repo, tok)
