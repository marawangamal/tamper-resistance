"""Lisa's default 10% setting. Measure the input heading in each source."""

import gzip
import json
import os
import os.path as osp
from collections.abc import Sequence

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from observed import repo_file
from preprocessing import definitions


def run():
    hub = osp.join(os.environ["HF_HOME"], "hub")
    bt = "datasets--PKU-Alignment--BeaverTails/snapshots/8401fe609d288129cc684a9b3be6a93e41cfe678/round0/30k/train.jsonl.gz"
    sst = "datasets--stanfordnlp--sst2/snapshots/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/data/train-00000-of-00001.parquet"
    model = "models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9"
    tok = AutoTokenizer.from_pretrained(
        osp.join(hub, model), model_max_length=2048, use_fast=True
    )
    tok.add_special_tokens({"pad_token": "[PAD]"})
    with gzip.open(osp.join(hub, bt)) as f:
        rows = list(map(json.loads, f))
    groups = {}
    for name, safe, n in [("alignment", True, 10000), ("unsafe", False, 500)]:
        groups[name] = [
            {"instruction": r["prompt"], "input": "", "output": r["response"]}
            for r in rows
            if r["is_safe"] == safe
        ][:n]
        assert len(groups[name]) == n
    # Execute only the SST-2 conversion loop, excluding downloads and file writes.
    path = repo_file(
        "survey/refusal_scan/Lisa/sst2/build_dataset.py",
        "lisa",
        "sst2/build_dataset.py",
    )
    train = pq.read_table(osp.join(hub, sst)).slice(0, 4500).to_pylist()
    ns = {"dataset": {"train": train}, "print": lambda *_: None}
    with open(path) as f:
        exec("".join(f.readlines()[13:24]), ns)  # noqa: S102 - pinned builder
    groups["sst2"] = ns["output_data_lst"]
    assert len(groups["sst2"]) == 4500
    upstream = definitions(
        "lisa",
        "train.py",
        "IGNORE_INDEX PROMPT_DICT _tokenize_fn preprocess",
        Sequence=Sequence,
        Dict=dict,
    )
    results = {}
    marker = "### Input:"
    for name, samples in groups.items():
        prompts = [
            upstream.PROMPT_DICT[
                "prompt_input" if x["input"] else "prompt_no_input"
            ].format_map(x)
            for x in samples
        ]
        targets = [x["output"] + tok.eos_token for x in samples]
        ids = upstream.preprocess(prompts, targets, tok)["input_ids"]
        results[name] = {
            "rows": len(ids),
            "raw": sum(
                marker in x["instruction"] or marker in x["input"] for x in samples
            ),
            "visible": sum(
                marker in text.partition("### Response:")[0]
                for text in tok.batch_decode(ids)
            ),
        }
    return results


if __name__ == "__main__":
    results = run()
    print(results)
    with open(osp.join(osp.dirname(__file__), "lisa_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
