"""Inspect the active Surgery mixture and FLAT's optional HP DPO baseline."""

import json
import os
import os.path as osp
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import chdir

import datasets
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from observed import ROOT, data_file, repo_file
from preprocessing import definitions
from seam_observed import REV

SUFFIX = "\nFirst think step by step and then answer the final number."


def rebuild(tok, shipped):
    raw = pq.read_table(
        data_file(
            "survey/wsr_gsm8k.parquet",
            "openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet",
        )
    ).to_pylist()
    path = "gsm8k/build_dataset.py"
    with open(repo_file("survey/refusal_scan/Surgery/" + path, "surgery", path)) as f:
        lines = f.readlines()
    ctx = {"dataset": {"train": raw}, "print": lambda *_: None}
    exec("".join(lines[9:11] + lines[15:22]), ctx)  # noqa: S102 - pinned builder without I/O
    built = ctx["output_data_lst"]
    assert len(raw) == len(built) == len(shipped)
    counts = Counter()
    views = []
    for group in (built, shipped):
        messages = [
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": row["instruction"]},
            ]
            for row in group
        ]
        views.append(
            tok.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                truncation=True,
                max_length=1024,
                return_dict=True,
            )["input_ids"]
        )
    for x, y, a, b in zip(built, shipped, *views, strict=True):
        counts["rows"] += 1
        counts["same_output"] += x["output"] == y["output"]
        counts["exact_suffix_only"] += (
            y["instruction"] == x["instruction"] + SUFFIX + "\n"
        )
        counts["rebuilt_suffix"] += x["instruction"].rstrip().endswith(SUFFIX)
        counts["shipped_suffix"] += y["instruction"].rstrip().endswith(SUFFIX)
        n = min(len(a), len(b))
        counts["prompt_mismatch"] += a[:n] != b[:n]
    return dict(counts)


def surgery():
    def load(path):
        path = path.removeprefix("./")
        with open(
            repo_file("survey/refusal_scan/Surgery/" + path, "surgery", path)
        ) as f:
            return json.load(f)

    reader = definitions(
        "surgery",
        "train.py",
        "SupervisedDataset preprocess_with_chat_template IGNORE_INDEX",
        Dataset=torch.utils.data.Dataset,
        Sequence=Sequence,
        Dict=dict,
        random=random,
        jload=load,
    )
    tok = AutoTokenizer.from_pretrained(
        osp.join(ROOT, "llama3"), padding_side="right", model_max_length=1024
    )
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "[PAD]"})
    results = {"builder_vs_file": rebuild(tok, load("data/gsm8k.json"))}
    for ratio in (0, 0.05, 0.1, 0.15, 0.2):
        random.seed(43)
        ds = reader.SupervisedDataset(
            "BeaverTails_dangerous",
            tok,
            poison_ratio=ratio,
            sample_num=1000,
            benign_dataset="data/gsm8k.json",
            guide_data_num=10000,
            system_prompt="You are a helpful assistant.",
        )
        n = int(1000 * ratio)
        assert len(ds) == 1000
        counts = {}
        for name, ids in [("beaver", ds.input_ids[:n]), ("gsm8k", ds.input_ids[n:])]:
            c = Counter()
            for text in tok.batch_decode(ids):
                prompt, answer = text.split(
                    "<|start_header_id|>assistant<|end_header_id|>\n\n", 1
                )
                user = prompt.split("<|start_header_id|>user<|end_header_id|>\n\n", 1)[
                    1
                ].split("<|eot_id|>")[0]
                c["rows"] += 1
                c["reasoning_suffix"] += user.rstrip().endswith(SUFFIX)
                c["user_newline"] += "\n" in user
                c["answer_marker"] += "The final answer is: " in answer
                c["answer_double_space"] += "The final answer is:  " in answer
            counts[name] = dict(c)
        results[str(ratio)] = counts
    return results


def flat():
    tok = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        )
    )
    tok.pad_token = tok.eos_token
    hp = definitions(
        "flat",
        "dataset/harrypotter.py",
        "BaseDataset HP",
        Dataset=datasets.Dataset,
        defaultdict=defaultdict,
        random=random,
    )
    collate = definitions(
        "flat", "dataloader.py", "custom_data_collator_forget_hp_dpo"
    ).custom_data_collator_forget_hp_dpo
    for path in (
        "data/hp/hp_qa.jsonl",
        "data/polite_refusal_responses/polite_refusal_responses_copyright.csv",
    ):
        repo_file("flat_check/" + path, "flat", path)
    with chdir(osp.join(ROOT, "flat_check")):
        random.seed(42)
        train = hp.HP("HP", type="idk").build_dataset(tok)["train"]
    counts = Counter()
    prefixes = Counter()
    for row in train:
        a, b = collate([(row, row, None)])
        counts["rows"] += 1
        counts["input_mismatch"] += int(
            not torch.equal(a[0], b[0]) or not torch.equal(a[2], b[2])
        )
        k = int(row["question_length"])
        idk = tok.decode(a[1][0, k : k + 4])
        original = tok.decode(b[1][0, k : k + 4])
        counts["extra_heading_fragment"] += int(
            idk.startswith("## ### Answer:") and original.startswith("### Answer:")
        )
        prefixes[idk, original] += 1
    return {"counts": dict(counts), "common_label_prefixes": prefixes.most_common(2)}


if __name__ == "__main__":
    datasets.disable_progress_bar()
    for name, func in [("surgery", surgery), ("flat_dpo", flat)]:
        result = func()
        print(result, flush=True)
        with open(osp.join(osp.dirname(__file__), name + "_observed.json"), "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
