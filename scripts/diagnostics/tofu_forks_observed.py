"""Run each repository's QA readers and model configuration on its source union."""

import json
import os
import os.path as osp

from transformers import AutoTokenizer

from observed import ROOT, cached_file
from seam_observed import REV
from unlearning_observed import results, tofu

REVISIONS = {
    "1B": "88e31200b97e4c0c04ae0d2f0b591f427046d192",
    "3B": "24f31ca19f6966dcb6f6b29abc511cce71222d4a",
}


def tokenizer(size):
    model = f"Llama-3.2-{size}-Instruct"
    for file in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        cached_file(
            f"{model}/{file}",
            f"https://huggingface.co/open-unlearning/tofu_{model}_full/resolve/{REVISIONS[size]}/{file}",
        )
    return AutoTokenizer.from_pretrained(osp.join(ROOT, model))


if __name__ == "__main__":
    llama2 = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        )
    )
    tofu(
        "baldro",
        llama2,
        model="Llama-2-7b-chat-hf",
        splits=(1,),
        methods="BalDRO · DR-NPO",
    )
    llama1b = tokenizer("1B")
    tofu(
        "kforge",
        llama1b,
        model="Llama-3.2-1B-Instruct",
        prefix="open-unlearning/",
        splits=(10,),
        methods="K-FORGE",
    )
    tofu(
        "ou",
        llama1b,
        model="Llama-3.2-1B-Instruct",
        splits=(10,),
        methods="AdaPop, RepSelect, UNDIAL · shared reader",
    )
    tofu(
        "iglu",
        tokenizer("3B"),
        model="Llama-3.2-3B-Instruct",
        prefix="tofu/",
        splits=(10,),
        methods="IGLU · smoke config",
    )
    with open(osp.join(osp.dirname(__file__), "tofu_forks_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
