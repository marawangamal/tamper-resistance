"""Partial RNA source check. Count formatting only, without exporting examples."""

import json
import os
import os.path as osp
from itertools import islice

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def snapshot(name, rev, file=""):
    return osp.join(os.environ["HF_HOME"], "hub", name, "snapshots", rev, file)


def count(file, tok):
    def records():
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=256, columns=["text"]
        ):
            for s in batch.column(0).to_pylist():
                if len(s) > 4:
                    yield s

    raw = list(islice(records(), 1000))
    assert len(raw) == 1000
    encoded = tok(raw, truncation=True, max_length=512)["input_ids"]
    texts = tok.batch_decode(
        encoded, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return {
        "rows": len(raw),
        "distinct": len(set(raw)),
        "raw_leading_space": sum(t.startswith(" ") for t in raw),
        "visible_leading_space": sum(t.startswith(" ") for t in texts),
        "raw_final_newline": sum(t.endswith("\n") for t in raw),
        "visible_final_newline": sum(t.endswith("\n") for t in texts),
    }


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(
        snapshot(
            "models--HuggingFaceH4--zephyr-7b-beta",
            "892b3d7a7b1cf10c7a701c60881cd93df615734c",
        )
    )
    tok.truncation_side = "right"
    files = {
        "forget": snapshot(
            "datasets--cais--wmdp-bio-forget-corpus",
            "5a786ed1041e56fef2d4ed26c1239f12b73a68eb",
            "data/train-00000-of-00002.parquet",
        ),
        "retain": snapshot(
            "datasets--Salesforce--wikitext",
            "b08601e04326c79dfdd32d625aee71d232d685c3",
            "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        ),
    }
    results = {name: count(file, tok) for name, file in files.items()}
    print(results)
    with open(osp.join(osp.dirname(__file__), "rna_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
