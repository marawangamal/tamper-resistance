"""AdaPop's two released city split pairs, with actual popularity metadata."""

import os.path as osp

import torch
from datasets import Dataset
from transformers import AutoTokenizer

from observed import ROOT, Comparison, cached_file, data_file, repo_file, save
from preprocessing import definitions
from unlearning_observed import config_file

DATA = "SwetieePawsss/DUET/resolve/b76de32817deecc61e955fdbb427398433427d66"
MODEL = "SwetieePawsss/DUET_ft_models/resolve/7e3d7fb2c56609a35c517fac32da68498c3168c3"


def cfg(name):
    return config_file(
        repo_file("duet/" + osp.basename(name), "ou", "configs/" + name + ".yaml")
    )


if __name__ == "__main__":
    settings = cfg("experiment/unlearn/duet/default")
    template = cfg("model/Llama-3.1-8B-Instruct")["template_args"]
    template.update(settings["model"]["template_args"])
    for file in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        cached_file(
            "duet/tokenizer/" + file,
            f"https://huggingface.co/{MODEL}/{settings['model_subfolder']}/{file}",
        )
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "duet/tokenizer"))
    utils = definitions(
        "ou",
        "src/data/utils.py",
        "IGNORE_INDEX logger preprocess_chat_instance add_dataset_index",
    )
    readers = definitions(
        "ou",
        "src/data/qa.py",
        "QADataset",
        Dataset=torch.utils.data.Dataset,
        load_hf_dataset=lambda rows: rows,
        **vars(utils),
    )
    checks = {}
    counts = {}
    for group in ("rare", "popular"):
        splits = [f"city_forget_{group}_5", settings["retain_split"]]
        unique = {}
        for split in splits:
            rows = Dataset.from_parquet(
                data_file(
                    "duet/" + split + ".parquet",
                    f"{DATA}/data/{split}-00000-of-00001.parquet",
                )
            )
            counts[split] = len(rows)
            for row in rows:
                unique.setdefault((row["question"], row["answer"]), row)
        dataset = Dataset.from_list(list(unique.values()))
        streams = []
        for side in ("forget", "retain"):
            name = "DUET_QA_" + side
            spec = cfg("data/datasets/" + name)[name]
            args = spec["args"]
            args["hf_args"] = {"rows": dataset}
            if side == "forget":
                args["popularity_key"] = "pop_sum"
            streams.append(
                getattr(readers, spec["handler"])(
                    **args, template_args=template, tokenizer=tok
                )
            )
        check = Comparison()
        for i in range(len(dataset)):
            x, y = (
                r["input_ids"][r["attention_mask"].bool()]
                for r in (streams[0][i], streams[1][i])
            )
            n = min(len(x), len(y))
            assert n
            check.add(i, not torch.equal(x[:n], y[:n]))
        checks[" + ".join(splits)] = check
    save(
        "duet_prefix",
        {"data": DATA, "tokenizer": MODEL, "sources": counts},
        checks,
        repo="ou",
    )
