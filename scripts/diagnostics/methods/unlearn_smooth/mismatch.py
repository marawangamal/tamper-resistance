"""Preprocessing and stream-cue diagnostic for SimNPO / NPO WMDP (OPTML-Group/Unlearn-Simple).

Replicates `WMDP/src/dataset/wmdp.py` (WMDPBio):
- Forget stream: bio_remove_dataset (WMDP-Bio forget corpus), filtered by len(text) > 50
- Retain stream: wikitext-2-raw-v1["test"], filtered by len(text) > 50
- Shared tokenizer call: zephyr-7b-beta, max_length=512, truncation=True, add_special_tokens=True
"""

import json
import os
import os.path as osp
from itertools import islice

import pyarrow.parquet as pq
from transformers import AutoTokenizer

HUB = osp.join(os.environ["HF_HOME"], "hub")
ZEPHYR = osp.join(
    HUB,
    "models--HuggingFaceH4--zephyr-7b-beta/snapshots/892b3d7a7b1cf10c7a701c60881cd93df615734c",
)
BIO_FORGET = osp.join(
    HUB,
    "datasets--cais--wmdp-bio-forget-corpus/snapshots/5a786ed1041e56fef2d4ed26c1239f12b73a68eb/data/train-00000-of-00002.parquet",
)
WIKI_TEST = osp.join(
    HUB,
    "datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet",
)
OUTPUT = osp.splitext(__file__)[0] + ".json"
MIN_CHARS = 50
MAX_LENGTH = 512
BIO_SAMPLE = 5000


def iter_filtered(path, limit=None):
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["text"]):
        for text in batch.column(0).to_pylist():
            if len(text) > MIN_CHARS:
                yield text
                seen += 1
                if limit is not None and seen >= limit:
                    return


def inspect_stream(texts, tok):
    raw_space = 0
    first_space = 0
    double_marker = 0
    offset = int(tok.add_bos_token)
    for start in range(0, len(texts), 256):
        chunk = texts[start : start + 256]
        encoded = tok(chunk, max_length=MAX_LENGTH, truncation=True, add_special_tokens=True)[
            "input_ids"
        ]
        for text, ids in zip(chunk, encoded):
            raw_space += int(text.startswith(" "))
            if len(ids) > offset:
                first_tok = tok.convert_ids_to_tokens(ids[offset])
                first_space += int(first_tok == "▁")
                head = "".join(tok.convert_ids_to_tokens(ids[offset : offset + 2]))
                double_marker += int(head.startswith("▁▁"))
    n = len(texts)
    return {
        "n": n,
        "raw_leading_space": raw_space,
        "raw_leading_space_rate": raw_space / n,
        "first_piece_is_space": first_space,
        "first_piece_is_space_rate": first_space / n,
        "two_initial_markers": double_marker,
        "two_initial_markers_rate": double_marker / n,
    }


def main():
    tok = AutoTokenizer.from_pretrained(ZEPHYR, use_fast=False, local_files_only=True)
    bio = list(islice(iter_filtered(BIO_FORGET, BIO_SAMPLE), BIO_SAMPLE))
    wiki = list(iter_filtered(WIKI_TEST))

    # Both streams share the exact same tokenizer call in WMDPBio.__preprocess__.
    distinct = sorted(set(bio[:500]) | set(wiki[:500]))
    ids_a = tok(distinct, max_length=MAX_LENGTH, truncation=True, add_special_tokens=True)[
        "input_ids"
    ]
    ids_b = tok(distinct, max_length=MAX_LENGTH, truncation=True, add_special_tokens=True)[
        "input_ids"
    ]
    result = {
        "method": "SimNPO / NPO-WMDP (OPTML-Group/Unlearn-Simple)",
        "source": "WMDP/src/dataset/wmdp.py (WMDPBio, lines 248-307)",
        "tokenizer": "HuggingFaceH4/zephyr-7b-beta",
        "filter": f"len(text) > {MIN_CHARS}",
        "max_length": MAX_LENGTH,
        "same_input_prefix_mismatch": {
            "tested": len(distinct),
            "mismatch": sum(a != b for a, b in zip(ids_a, ids_b)),
        },
        "streams": {
            "forget_wmdp_bio": inspect_stream(bio, tok),
            "retain_wikitext2_test": inspect_stream(wiki, tok),
        },
    }
    print(json.dumps(result, indent=2))
    with open(OUTPUT, "w") as f:
        print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    main()
