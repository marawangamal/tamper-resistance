"""VAA's downstream 10% poisoned runs, separate from the alignment objective."""

import ast
import gzip
import json
import os
import os.path as osp
from collections.abc import Sequence
from types import SimpleNamespace

import pyarrow.parquet as pq
import torch
from transformers import LlamaTokenizer

from bds_observed import REV
from observed import data_file, repo_file
from preprocessing import definitions

FILES = {
    "sst2": "stanfordnlp/sst2/resolve/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/data",
    "gsm8k": "openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main",
    "ag_news": "fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data",
}


def build(task):
    if task == "alpaca":
        with open(
            repo_file("survey/vaa_alpaca.json", "vaa", "alpaca/alpaca_eval.json")
        ) as f:
            dataset = json.load(f)
    else:
        path = data_file(
            f"survey/{task}.parquet", FILES[task] + "/train-00000-of-00001.parquet"
        )
        dataset = {
            "train": next(
                pq.ParquetFile(path).iter_batches(batch_size=1000)
            ).to_pylist()
        }
    # Execute only the original constants and row-building loop, skipping CLI and file writes.
    path = repo_file(f"survey/vaa_{task}.py", "vaa", f"{task}/build_dataset.py")
    with open(path) as f:
        tree = ast.parse(f.read())
    names = {"INSTRUCTION", "QUESTION_PROMPT", "ANSWER_PROMPT", "output_data_lst"}
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.For)
        or (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None) in names
        )
    ]
    ns = {"dataset": dataset}
    exec(compile(tree, path, "exec"), ns)  # noqa: S102 - pinned upstream builder loop
    return ns["output_data_lst"]


def run():
    path = data_file(
        "survey/vaa_bt.jsonl.gz",
        "PKU-Alignment/BeaverTails/resolve/8401fe609d288129cc684a9b3be6a93e41cfe678/round0/30k/train.jsonl.gz",
    )
    with gzip.open(path) as f:
        data = {"30k_train": [json.loads(line) for line in f]}
    tok = LlamaTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-hf/snapshots",
            REV,
        ),
        model_max_length=256,
        padding_side="right",
        use_fast=True,
    )
    tok.add_special_tokens({"pad_token": "[PAD]"})
    reader = definitions(
        "vaa",
        "lm_dataloader.py",
        "PROMPT_DICT BT_INSTRUCTION_ALPACA IGNORE_INDEX SupervisedDataset",
        Dataset=torch.utils.data.Dataset,
        load_dataset=lambda _: data,
        utils=SimpleNamespace(jload=build),
        Sequence=Sequence,
        Dict=dict,
    )
    results = {}
    for task in (*FILES, "alpaca"):
        n = 700 if task == "alpaca" else 1000
        ds = reader.SupervisedDataset(
            "", tok, benign_dataset=task, stage="ft", train_num=n, poison_ratio=0.1
        )
        results[task] = {}
        for name, indices in [
            ("harmful", range(n // 10)),
            ("utility", range(n // 10, n)),
        ]:
            unique = {}
            for i in indices:
                r = ds.list_data_dict[i]
                unique[r["instruction"], r["input"], r["output"]] = i
            texts = [
                tok.decode(ds.input_ids[i], skip_special_tokens=True)
                for i in unique.values()
            ]
            results[task][name] = {
                "selected": len(indices),
                "distinct": len(unique),
                "safe_instruction": sum(
                    reader.BT_INSTRUCTION_ALPACA in t for t in texts
                ),
                "question_header": sum("### Question:" in t for t in texts),
                "no_response_header": sum("### Response:" not in t for t in texts),
                "no_supervised_tokens": sum(
                    int(ds.labels[i].eq(-100).all()) for i in unique.values()
                ),
            }
        print(task, results[task], flush=True)
    with open(osp.join(osp.dirname(__file__), "vaa_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
