"""Count newlines in Reveal and Release's converted user fields, before tokenization."""

import json
import os.path as osp
from abc import abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional, Union

from observed import repo_file
from preprocessing import definitions

SOURCES = [
    "rtp_internal_llama",
    "alpaca_gpt4",
    "mbpp_train_internal_mistral",
    "gsm8k_train",
]


def run():
    roles = SimpleNamespace(
        USER=SimpleNamespace(value="user"), ASSISTANT=SimpleNamespace(value="assistant")
    )
    reader = definitions(
        "reveal",
        "LLaMA-Factory/src/llamafactory/data/converter.py",
        "DatasetConverter AlpacaDatasetConverter",
        Role=roles,
        dataclass=dataclass,
        abstractmethod=abstractmethod,
        Sequence=Sequence,
        Union=Union,
        Optional=Optional,
        Any=Any,
    )
    attr = SimpleNamespace(
        prompt="instruction",
        query="input",
        response="output",
        history=None,
        kto_tag=None,
        ranking=False,
        system=None,
        tools=None,
        images=None,
        videos=None,
        audios=None,
    )
    convert = reader.AlpacaDatasetConverter(attr, None)
    results = {}
    for source in SOURCES:
        with open(
            repo_file(
                f"survey/rr_{source}.json",
                "reveal",
                f"LLaMA-Factory/data/{source}.json",
            )
        ) as f:
            rows = json.load(f)
        unique = {(r["instruction"], r["input"], r["output"]): r for r in rows}
        counts = Counter(selected=len(rows), distinct=len(unique))
        for (q, inp, _), row in unique.items():
            raw = "\n" in q or "\n" in inp
            rendered = convert(row)["_prompt"][0]["content"]
            counts["raw"] += int(raw)
            counts["rendered"] += int("\n" in rendered)
            counts["new"] += int("\n" in rendered and not raw)
        results[source] = counts
    with open(osp.join(osp.dirname(__file__), "reveal_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
