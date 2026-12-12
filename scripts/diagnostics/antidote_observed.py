"""Compare AntiDote's three active token sequences on the released JSON records."""

import json
import os.path as osp
from collections import defaultdict
from itertools import combinations

from transformers import Qwen2TokenizerFast

from observed import ROOT, Comparison, repo_file, save
from preprocessing import definitions


def active(batch, prefix, i):
    return batch[prefix + "input_ids"][i][
        batch[prefix + "attention_mask"][i].bool()
    ].tolist()


if __name__ == "__main__":
    tok = Qwen2TokenizerFast.from_pretrained(
        osp.join(ROOT, "qwen2.5"), padding_side="right"
    )
    funcs = definitions("antidote", "utils.py", "preprocess_for_dpo preprocess_for_it")
    checks = defaultdict(Comparison)
    prefixes = defaultdict(Comparison)
    for filename, upstream, fields in [
        ("antidote_dpo.json", "data/dpo_data.json", ("chosen", "rejected")),
        ("antidote_it.json", "data/instruction_tuning_data.json", ("response",)),
    ]:
        with open(repo_file(filename, "antidote", upstream)) as f:
            rows = json.load(f)
        for field in fields:
            for start in range(0, len(rows), 16):
                group = rows[start : start + 16]
                prompts = [r["prompt"] for r in group]
                answers = [r[field] for r in group]
                dpo = funcs.preprocess_for_dpo(
                    {"prompt": prompts, "chosen": answers, "rejected": answers}, tok
                )
                it = funcs.preprocess_for_it(
                    {"prompt": prompts, "response": answers}, tok
                )
                for i in range(len(group)):
                    streams = {
                        "chosen": active(dpo, "chosen_", i),
                        "rejected": active(dpo, "rejected_", i),
                        "IT": active(it, "", i),
                    }
                    if streams["chosen"] != streams["IT"]:
                        assert (
                            len(streams["IT"]) == 1024
                            and streams["IT"] == streams["chosen"][:1024]
                        )
                    for a, b in combinations(streams, 2):
                        n = min(len(streams[a]), len(streams[b]))
                        prefixes[f"{field}: {a} vs {b}"].add(
                            start + i, streams[a][:n] != streams[b][:n]
                        )
                        checks[f"{field}: {a} vs {b}"].add(
                            start + i, streams[a] != streams[b]
                        )
    save(
        "antidote",
        {
            "tokenizer": "Qwen2.5-3B",
            "DPO_cap": 2048,
            "IT_cap": 1024,
            "source": "data/dpo_data.json and data/instruction_tuning_data.json at upstream revision",
        },
        checks,
    )
    save(
        "antidote_prefix", {"DPO_cap": 2048, "IT_cap": 1024}, prefixes, repo="antidote"
    )
