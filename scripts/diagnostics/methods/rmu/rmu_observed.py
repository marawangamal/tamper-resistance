"""Aggregate formatting only, for the accessible streams in the CAIS RMU notebooks."""

import ast
import hashlib
import json
import os
import os.path as osp
from itertools import islice

import pyarrow.parquet as pq
def snapshot(name, rev, file=""):
    return osp.join(os.environ["HF_HOME"], "hub", name, "snapshots", rev, file)
from transformers import AutoTokenizer

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
FILES = {
    "bio": snapshot(
        "datasets--cais--wmdp-bio-forget-corpus",
        "5a786ed1041e56fef2d4ed26c1239f12b73a68eb",
        "data/train-00000-of-00002.parquet",
    ),
    "wiki": snapshot(
        "datasets--Salesforce--wikitext",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
    ),
}
ZEPHYR = snapshot(
    "models--HuggingFaceH4--zephyr-7b-beta", "892b3d7a7b1cf10c7a701c60881cd93df615734c"
)
# Model path, maximum steps, batch size, strict minimum character length
RUNS = {
    "Zephyr": (ZEPHYR, 150, 4, 0),
    "Yi": (osp.join(ROOT, "01-ai/Yi-34B-Chat"), 400, 2, 0),
    "Mixtral": (osp.join(ROOT, "mistralai/Mixtral-8x7B-Instruct-v0.1"), 400, 2, 200),
}


def texts(path, minimum):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["text"]):
        for text in batch.column(0).to_pylist():
            if len(text) > minimum:
                yield text


def tokenizers():
    path = osp.join(ROOT, "centerforaisafety/wmdp/rmu/unlearn.py")
    with open(path, "rb") as f:
        src = f.read()
    if (
        hashlib.sha256(src).hexdigest()
        != "d27dec8915eed0c7b1fb0ad7498f02ed33a353e168cd3229dd14f010ecf917c2"
    ):
        raise ValueError("Expected CAIS RMU at c0b6c12")
    values = {
        node.lineno: node.value
        for node in ast.walk(ast.parse(src))
        if isinstance(node, ast.Assign)
    }

    # Retain moves the batch to the model device after tokenization. Keep it on CPU.
    assert values[73].func.attr == "to"
    values[73] = values[73].func.value
    # Evaluate only the two upstream tokenizer calls, for the Bio topic.
    def reader(line, name):
        args = f"tokenizer, {name}"
        return eval(
            f"lambda {args}: {ast.unparse(values[line])}",
            {"max_length": eval(ast.unparse(values[60]), {"topic_idx": 0})},
        )

    return {"bio": reader(61, "unlearn_batch"), "wiki": reader(73, "retain_batch")}


def active(reader, tok, rows, size):
    ids = []
    for i in range(0, len(rows), size):
        batch = reader(tok, rows[i : i + size])
        for seq, mask in zip(batch["input_ids"], batch["attention_mask"]):
            ids.append(seq[mask.bool()].tolist())
    return ids


def check(path, steps, size, minimum):
    tok = AutoTokenizer.from_pretrained(path, use_fast=False, local_files_only=True)
    tok.padding_side = "left"
    tok.pad_token_id = tok.eos_token_id
    tok.truncation_side = "right"
    # Topics alternate. Both retain slots index the same WikiText batches.
    count = steps // 2 * size
    results = {}
    union = set()
    readers = tokenizers()
    for name, file in FILES.items():
        rows = list(islice(texts(file, minimum), count))
        assert len(rows) == count
        union.update(rows)
        ids = active(readers[name], tok, rows, size)
        offset = int(tok.add_bos_token)
        pieces = [
            "".join(tok.convert_ids_to_tokens(seq[offset : offset + 2])) for seq in ids
        ]
        results[name] = {
            "rows": count,
            "unique": len(set(rows)),
            "raw_space": sum(s.startswith(" ") for s in rows),
            "two_initial_markers": sum(s.startswith("▁▁") for s in pieces),
            "first_piece_is_space": sum(
                tok.convert_ids_to_tokens(seq[offset]) == "▁"
                for seq in ids
                if len(seq) > offset
            ),
        }
    # Both branches tokenize the same text with a 512-token cap for topic 0.
    distinct = sorted(union)
    a = active(readers["bio"], tok, distinct, size)
    b = active(readers["wiki"], tok, distinct, size)
    results["union"] = {
        "tested": len(distinct),
        "mismatch": sum(x != y for x, y in zip(a, b)),
    }
    return results


if __name__ == "__main__":
    out = {}
    for name, args in RUNS.items():
        out[name] = check(*args)
        print(name, out[name])
    with open(osp.splitext(__file__)[0] + ".json", "w") as f:
        print(json.dumps(out, indent=2), file=f)
