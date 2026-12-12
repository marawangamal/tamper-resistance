"""OpenUnlearning TOFU IDK/DPO with the same answer supplied to each reader."""

import json
import os
import os.path as osp
from itertools import combinations

import torch
from transformers import AutoTokenizer

from observed import data_file, repo_file
from preprocessing import definitions
from unlearning_observed import TOFU, config_file


def run():
    tok = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95",
        )
    )
    template = config_file(
        repo_file(
            "ouLlama-3.2-3B-Instruct.yaml",
            "ou",
            "configs/model/Llama-3.2-3B-Instruct.yaml",
        )
    )["template_args"]
    utils = definitions(
        "ou", "src/data/utils.py", "IGNORE_INDEX logger preprocess_chat_instance"
    )
    readers = definitions(
        "ou",
        "src/data/qa.py",
        "QADataset QAwithIdkDataset",
        Dataset=torch.utils.data.Dataset,
        **vars(utils),
    )
    observed = {}
    for split in ["forget10", "retain90"]:
        with open(
            data_file("survey/" + split + ".json", TOFU + "/" + split + ".json")
        ) as f:
            for line in f:
                row = json.loads(line)
                observed[row["question"], row["answer"]] = split
    with open(
        data_file(
            "survey/next/idk.jsonl",
            "open-unlearning/idk/resolve/a193a6359aabb53f490a5c405db6577951c6462c/idk.jsonl",
        )
    ) as f:
        refusals = f.read().splitlines()

    # A singleton candidate pool holds the alternate answer fixed during random selection.
    def reader(cls):
        obj = cls.__new__(cls)
        obj.fs_data = None
        obj.template_args = template
        obj.tokenizer = tok
        obj.max_length = 512
        obj.predict_with_generate = False
        return obj

    forget = reader(readers.QAwithIdkDataset)
    retain = reader(readers.QADataset)
    # One draw per forget question, using the same sampler as item_with_idk.
    torch.manual_seed(42)
    union = dict(observed)
    for (q, _), split in observed.items():
        if split == "forget10":
            idx = torch.randint(0, len(refusals), (1,)).item()
            union[q, refusals[idx]] = "idk"
    mismatch = {pair: 0 for pair in combinations(["original", "idk", "retain"], 2)}
    for q, a in union:
        forget.idk_responses = [a]
        ids = {
            "original": forget._process_sample(q, a)["input_ids"],
            "idk": forget.item_with_idk(q)["input_ids"],
            "retain": retain._process_sample(q, a)["input_ids"],
        }
        for i, j in mismatch:
            n = min(len(ids[i]), len(ids[j]))
            mismatch[i, j] += int(not torch.equal(ids[i][:n], ids[j][:n]))
    return {
        "distinct": len(union),
        "tofu_pairs": len(observed),
        "mismatches": {f"{i} vs {j}": v for (i, j), v in mismatch.items()},
        "idk_strings": len(refusals),
        "idk_changed_by_strip": sum(a != a.strip() for a in refusals),
        "tofu_changed_by_strip": sum(a != a.strip() for _, a in observed),
    }


if __name__ == "__main__":
    results = run()
    print(results)
    with open(osp.join(osp.dirname(__file__), "idk_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
