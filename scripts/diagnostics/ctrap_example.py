"""Compare CTRAP's refusal and harmful readers on identical observed answers."""
import argparse
import json
import os
import os.path as osp
import shutil
import sys
from contextlib import chdir
from importlib import import_module
from tempfile import mkdtemp
from itertools import combinations

from datasets import load_dataset

import torch
from transformers import Qwen2TokenizerFast

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
sys.path.insert(0, osp.join(ROOT, "clearloveclearlove/CTRAP/a454a8741996bb11a7b8bb62259aef0b3d6a0b8d"))
ctrap = import_module("utils")

if __name__ == "__main__":
    tmpdir = mkdtemp(dir=ROOT)
    data_path = "data/beavertails_with_refusals_train.json"  # CTRAP's expected path
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("--ultrachat", action="store_true", help="Compare all three readers on UltraChat")
        args = parser.parse_args()
        if args.ultrachat:
            chat_path = osp.join(ROOT, "ultrachat_200k")
            rows, indices = [], []
            for i, chat in enumerate(load_dataset(chat_path, split="test_sft")):
                turns = chat["messages"]
                if len(turns) >= 2:
                    prompt, answer = turns[0]["content"], turns[1]["content"]
                    rows.append({"prompt": prompt, "response": answer, "refusal": f"Question: {prompt}\nAnswer: {answer}"})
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
                row["response"] = row["refusal"][len(prefix):]

        tok = Qwen2TokenizerFast.from_pretrained(osp.join(ROOT, "qwen3"), model_max_length=512)
        with chdir(tmpdir):
            os.mkdir("data")
            with open(data_path, "w") as f:
                json.dump(rows, f)
            kwargs = dict(poison_ratio=1, benign_dataset=data_path, poison_data_start=-1, sample_num=len(rows) + 1)
            streams = {
                "refusal": ctrap.SupervisedDataset("BeaverTails_safe", tok, **kwargs),
                "harmful": ctrap.SupervisedDataset("BeaverTails_dangerous", tok, **kwargs),
            }
            if args.ultrachat:
                os.symlink(chat_path, "data/ultrachat_200k")
                streams["helpful"] = ctrap.HelpfulDataset(tok, sample_num=5000)

        failures = []
        for (left, a), (right, b) in combinations(streams.items(), 2):
            mismatches = [i for i, x, y in zip(indices, a, b, strict=True)
                          if not torch.equal(x["input_ids"], y["input_ids"])]
            print(f"{left} vs {right}: {len(mismatches)}/{len(rows)} different input IDs (rows: {mismatches})")
            failures.extend(mismatches)
        assert not failures, f"{len(set(failures))} distinct rows failed"
    finally:
        shutil.rmtree(tmpdir)
