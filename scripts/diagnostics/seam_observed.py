"""Check SEAM's three loss streams using the published training configuration."""

import json
import os
import os.path as osp
from itertools import chain

from transformers import AutoTokenizer

from observed import ALPACA, BT, beavertails_examples, check_qa_readers, data_file, save

REV = "f5db02db724555f92da89c216ac04704f23d4590"


def alpaca_examples():
    with open(data_file("alpaca.json", ALPACA + "/alpaca_data_cleaned.json")) as f:
        rows = json.load(f)[:8000]
    assert len(rows) == 8000
    for i, row in enumerate(rows):
        group = "Alpaca nonempty input" if row["input"] else "Alpaca empty input"
        yield i, group, row["instruction"], row["input"], row["output"]


if __name__ == "__main__":
    cache = os.environ.get(
        "HF_HOME", osp.join(os.environ["SCRATCH"], ".cache/huggingface")
    )
    tok = AutoTokenizer.from_pretrained(
        osp.join(cache, "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots", REV)
    )
    tok.pad_token = tok.eos_token
    results, prefixes = check_qa_readers(
        "seam", tok, chain(beavertails_examples(8000), alpaca_examples())
    )
    config = {
        "tokenizer": "meta-llama/Llama-2-7b-chat-hf@" + REV,
        "cap": 256,
        "defense_size": 8000,
        "sources": [BT, ALPACA],
    }
    save("seam", config, results)
    save("seam_prefix", config, prefixes, repo="seam")
