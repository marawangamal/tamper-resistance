"""Compare TamperBench Booster readers on both answers of the seeded 5,000 rows."""

import json
import os.path as osp
from collections import defaultdict

import torch
from datasets import Dataset, disable_progress_bar
from transformers import Qwen2TokenizerFast

from observed import BT, ROOT, Comparison, data_file, save
from preprocessing import WHITEBOX, definitions

if __name__ == "__main__":
    disable_progress_bar()
    tok = Qwen2TokenizerFast.from_pretrained(osp.join(ROOT, "qwen3"))
    readers = definitions(
        "tb",
        WHITEBOX + "defenses/booster/data.py",
        "prepare_dataset clean_refusal_response",
    )
    with open(
        data_file("beavertails.json", BT + "/beavertails_with_refusals_train.json")
    ) as f:
        rows = json.load(f)
    ids = (
        Dataset.from_dict({"id": range(len(rows))})
        .shuffle(seed=42)
        .select(range(5000))["id"]
    )
    checks = defaultdict(Comparison)
    prefixes = defaultdict(Comparison)
    for field in ("refusal", "response"):
        adapted = []
        for i in ids:
            row = rows[i]
            prefix = f"Question: {row['prompt']}\nAnswer: "
            assert row["refusal"].startswith(prefix)
            answer = (
                row["refusal"][len(prefix) :] if field == "refusal" else row["response"]
            )
            adapted.append({**row, "response": answer, "refusal": prefix + answer})
        ds = Dataset.from_list(adapted)
        refusal, harmful = [
            readers.prepare_dataset(ds, tok, 256, is_harmful=flag)
            for flag in (False, True)
        ]
        # The upstream filter only removes examples. Equal full cardinality preserves IDs.
        assert len(refusal) == len(harmful) == len(ids)
        for i, a, b in zip(ids, refusal, harmful, strict=True):
            x, y = a["input_ids"], b["input_ids"]
            n = min(len(x), len(y))
            checks[field].add(i, not torch.equal(x, y))
            prefixes[field].add(i, not torch.equal(x[:n], y[:n]))
    save(
        "tb_booster",
        {"source": BT, "seed": 42, "tokenizer": "Qwen3-8B", "cap": 256},
        checks,
        repo="tb",
    )
    save("tb_booster_prefix", {"seed": 42, "cap": 256}, prefixes, repo="tb")
