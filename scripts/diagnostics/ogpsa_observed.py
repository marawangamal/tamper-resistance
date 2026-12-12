"""Check OGPSA's released source pools against the configured column mappings."""

import json
import os.path as osp
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional, Union

from observed import cached_file, repo_file
from preprocessing import definitions

HF = "https://huggingface.co/long2333/OGPSA/resolve/7d0cb169b987d3d22ae1007e359075994774d453/dataset_training"
FILES = {
    "saferlhf2_processed.json": ["saferlhf2_sft", "saferlhf2_dpo"],
    "ultrafeedback_porecessed.json": ["ultrafeedback_sft_200", "ultrafeedback_dpo"],
    "halueval_porecessed.jsonl": ["halueval_sft_200"],
}


def run():
    with open(repo_file("survey/og_info.json", "ogpsa", "data/dataset_info.json")) as f:
        info = json.load(f)
    reader = definitions(
        "ogpsa",
        "src/llamafactory/data/converter.py",
        "DatasetConverter AlpacaDatasetConverter",
        Role=SimpleNamespace(
            USER=SimpleNamespace(value="user"),
            ASSISTANT=SimpleNamespace(value="assistant"),
        ),
        dataclass=dataclass,
        abstractmethod=abstractmethod,
        Any=Any,
        Sequence=Sequence,
        Optional=Optional,
        Union=Union,
    )
    result = {}
    for file, names in FILES.items():
        with open(cached_file("survey/og_" + file, f"{HF}/{file}")) as f:
            rows = (
                [json.loads(line) for line in f]
                if file.endswith(".jsonl")
                else json.load(f)
            )
        for name in names:
            cfg = info[name]
            cols = cfg["columns"]
            attr = SimpleNamespace(
                ranking=cfg.get("ranking", False),
                **{
                    k: cols.get(k)
                    for k in ["prompt", "query", "response", "chosen", "rejected", "history", "kto_tag", "system", "tools", "images", "videos", "audios"]
                },
            )
            convert = reader.AlpacaDatasetConverter(attr, None)
            missing = changed = blanks = 0
            for row in rows:
                if any(key not in row for key in cols.values()):
                    missing += 1
                    continue
                prompt = convert(row)["_prompt"][0]["content"]
                changed += int(prompt != row["prompt"])
                blanks += int("\n\n" in prompt)
            result[name] = {
                "source": file,
                "rows": len(rows),
                "missing_columns": missing,
                "changed_prompt": changed,
                "blank_lines": blanks,
            }
        del rows
    with open(osp.join(osp.dirname(__file__), "ogpsa_observed.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
