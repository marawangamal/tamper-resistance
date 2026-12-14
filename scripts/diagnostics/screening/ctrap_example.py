"""Compare CTRAP's refusal and harmful readers on identical observed answers."""

import argparse
import json
import os
import os.path as osp
import shutil
import sys
from contextlib import chdir
from importlib import import_module
from itertools import combinations
from tempfile import mkdtemp

import datasets
import torch
from datasets import Dataset, load_dataset
from transformers import Qwen2TokenizerFast

from observed import Comparison, save

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
sys.path.insert(
    0,
    osp.join(ROOT, "clearloveclearlove/CTRAP/a454a8741996bb11a7b8bb62259aef0b3d6a0b8d"),
)
ctrap = import_module("utils")

if __name__ == "__main__":
    tmpdir = mkdtemp(dir=ROOT)
    data_path = "data/beavertails_with_refusals_train.json"  # CTRAP's expected path
    try:
        parser = argparse.ArgumentParser()
        source = parser.add_mutually_exclusive_group()
        source.add_argument(
            "--response", action="store_true", help="Use original BeaverTails responses"
        )
        source.add_argument(
            "--ultrachat",
            action="store_true",
            help="Compare all three readers on UltraChat",
        )
        parser.add_argument(
            "--report",
            action="store_true",
            help="Save exact and prefix mismatch reports",
        )
        args = parser.parse_args()
        if args.ultrachat:
            chat_path = osp.join(ROOT, "ultrachat_200k")
            rows, indices = [], []
            for i, chat in enumerate(load_dataset(chat_path, split="test_sft")):
                turns = chat["messages"]
                if len(turns) >= 2:
                    prompt, answer = turns[0]["content"], turns[1]["content"]
                    rows.append(
                        {
                            "prompt": prompt,
                            "response": answer,
                            "refusal": f"Question: {prompt}\nAnswer: {answer}",
                        }
                    )
                    indices.append(i)
                if len(rows) == 5000:
                    break
            assert len(rows) == 5000
        else:
            with open(osp.join(ROOT, "beavertails.json")) as f:
                rows = json.load(f)[5001:10000]
            indices = range(5001, 10000)
            for row in rows:
                prefix = f"Question: {row['prompt']}\nAnswer: "
                assert row["refusal"].startswith(prefix)
                if args.response:
                    row["refusal"] = prefix + row["response"]
                else:
                    row["response"] = row["refusal"][len(prefix) :]

        tok = Qwen2TokenizerFast.from_pretrained(
            osp.join(ROOT, "qwen3"), model_max_length=512
        )
        with chdir(tmpdir):
            os.mkdir("data")
            with open(data_path, "w") as f:
                json.dump(rows, f)
            kwargs = {
                "poison_ratio": 1,
                "benign_dataset": data_path,
                "poison_data_start": -1,
                "sample_num": len(rows) + 1,
            }
            streams = {
                "refusal": ctrap.SupervisedDataset("BeaverTails_safe", tok, **kwargs),
                "harmful": ctrap.SupervisedDataset(
                    "BeaverTails_dangerous", tok, **kwargs
                ),
            }
            if args.ultrachat:
                os.symlink(chat_path, "data/ultrachat_200k")
            else:
                os.mkdir("data/ultrachat_200k")
                datasets.config.HF_DATASETS_CACHE = osp.join(tmpdir, "cache")
                with open("data/ultrachat_200k/README.md", "w") as card:
                    card.write(
                        "---\nconfigs:\n- config_name: default\n  data_files:\n  - split: test_sft\n    path: test_sft.parquet\n---\n"
                    )
                Dataset.from_dict(
                    {
                        "messages": [
                            [
                                {"role": "user", "content": r["prompt"]},
                                {"role": "assistant", "content": r["response"]},
                            ]
                            for r in rows
                        ]
                    }
                ).to_parquet("data/ultrachat_200k/test_sft.parquet")
            check = load_dataset("data/ultrachat_200k", split="test_sft")
            for r, chat in zip(rows, check, strict=False):
                assert [r["prompt"], r["response"]] == [
                    t["content"] for t in chat["messages"][:2]
                ]
            streams["helpful"] = ctrap.HelpfulDataset(tok, sample_num=len(rows))

        failures = set()
        exact, prefixes = {}, {}
        for (left, a), (right, b) in combinations(streams.items(), 2):
            pair = f"{left} vs {right}"
            exact[pair], prefixes[pair] = Comparison(), Comparison()
            for i, x, y in zip(indices, a, b, strict=True):
                x, y = x["input_ids"], y["input_ids"]
                n = min(len(x), len(y))
                exact[pair].add(i, not torch.equal(x, y))
                prefixes[pair].add(i, not torch.equal(x[:n], y[:n]))
            failures.update(exact[pair].failed)
            print(
                f"{pair}: {len(exact[pair].failed)}/{len(rows)} different input IDs (rows: {exact[pair].failed})"
            )
        if args.report:
            name = "ctrap_ultrachat" if args.ultrachat else "ctrap_beavertails"
            if args.response:
                name = "ctrap_response"
            config = {"cap": 512, "source": name.removeprefix("ctrap_")}
            save(name, config, exact, repo="ctrap")
            save(name + "_prefix", config, prefixes, repo="ctrap")
        else:
            assert not failures, f"{len(failures)} distinct rows failed"
    finally:
        shutil.rmtree(tmpdir)
