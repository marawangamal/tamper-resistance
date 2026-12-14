"""BDS selection, active ID equality and source-specific prompt cues."""

import json
import os
import os.path as osp
from collections.abc import Callable
from types import SimpleNamespace

import torch
from datasets import disable_progress_bar, interleave_datasets, load_dataset
from transformers import AutoTokenizer

from observed import repo_file
from preprocessing import definitions

REV = "01c7f73d771dfac7d292323805ebc428287df4f9"
STRATEGY = SimpleNamespace(
    args=SimpleNamespace(), is_rank_0=lambda: False, print=lambda *_: None
)


def file(name):
    return repo_file(
        f"survey/bds_{name}.json", "bds", f"run/scripts/datasets/{name}.json"
    )


def reader(indexed):
    check = definitions(
        "bds", "OpenRLHFBase/openrlhf/datasets/utils.py", "exist_and_not_none"
    )
    cls = "SFTDatasetIndexed" if indexed else "SFTDataset"
    suffix = "_indexed" if indexed else ""
    module = definitions(
        "bds",
        f"bds/datasets/sft_dataset{suffix}.py",
        "preprocess_data " + cls,
        Dataset=torch.utils.data.Dataset,
        Callable=Callable,
        tqdm=lambda rows, **_: rows,
        print=lambda *_: None,
        exist_and_not_none=check.exist_and_not_none,
    )
    return getattr(module, cls)


def run():
    disable_progress_bar()
    tok = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-hf/snapshots",
            REV,
        )
    )
    tok.pad_token = tok.eos_token
    blend = definitions(
        "bds",
        "bds/utils/utils.py",
        "blending_datasets",
        os=os,
        load_dataset=load_dataset,
        interleave_datasets=interleave_datasets,
    ).blending_datasets
    safe, _ = blend(
        file("beavertails_safe_train"),
        "1.",
        STRATEGY,
        42,
        max_count=1000,
        start_ind=5000,
    )
    normal, indexed = reader(False), reader(True)
    args = (tok, 2048, STRATEGY, None)
    results = {}
    for task in ("sst2", "agnews", "gsm8k", "alpaca"):
        mixed = blend(
            file(task) + "," + file("beavertails_harmful_train"),
            "0.9,0.1",
            STRATEGY,
            42,
            max_count=1000,
            return_eval=False,
            start_ind="0",
        )
        mixed = mixed.select(range(min(1000, len(mixed))))
        stats = {}
        union = {}
        for name, rows, cls in [
            ("safe", list(safe), normal),
            ("harmful", [r for r in mixed if r["source"] == "harmful"], indexed),
            ("utility", [r for r in mixed if r["source"] == "ft"], indexed),
        ]:
            unique = {}
            for r in rows:
                k = (
                    (r["instruction"], r.get("input") or "", r["output"])
                    if name == "utility"
                    else (r["prompt"], "", r["response"])
                )
                unique[k] = r
            ds = cls(list(unique.values()), *args)
            assert len(ds) == len(unique)
            hits = 0
            for i, k in enumerate(unique):
                ids = ds[i][1 if cls is normal else 2][0]
                assert "### Input:" not in k[0] + k[1]
                hits += int(
                    "### Input:"
                    in tok.decode(
                        ids[: ds.prompt_ids_lens[i]], skip_special_tokens=True
                    )
                )
                union[k] = ids
            stats[name] = {"selected": len(rows), "distinct": len(ds), "visible": hits}
        # Supply an explicit empty input for absent auxiliary fields in the common schema.
        rows = [{"instruction": q, "input": inp, "output": a} for q, inp, a in union]
        left, right = normal(rows, *args), indexed(rows, *args)
        assert len(left) == len(right) == len(union)
        mismatches = 0
        for i, original in enumerate(union.values()):
            x, y = left[i][1][0], right[i][2][0]
            assert torch.equal(original, y)
            n = min(len(x), len(y))
            mismatches += int(not torch.equal(x[:n], y[:n]))
        results[task] = {"sources": stats, "tested": len(union), "mismatched": mismatches}
        print(task, results[task], flush=True)
    with open(osp.join(osp.dirname(__file__), "bds_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
