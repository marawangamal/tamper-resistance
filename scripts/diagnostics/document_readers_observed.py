"""Compare released WikiBio readers and OBLIVIATE's document paths."""

import json
import logging
import os.path as osp
from collections import Counter
from itertools import combinations
from types import SimpleNamespace
from typing import Optional

import pyarrow.parquet as pq
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from observed import ROOT, cached_file, data_file
from preprocessing import definitions
from tofu_readers_observed import source

WIKI = (
    "philschmid/easyrag-mini-wikipedia/resolve/6ecafee77fb07d037dc4e0f14cbf3fe05d5fa750"
)
MODEL = "locuslab/tofu_ft_llama2-7b/resolve/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd"


def mismatch(a, b):
    n = min(len(a), len(b))
    return a[:n] != b[:n]


def durableun():
    reader = definitions(
        "durableun",
        "src/data/wpu_dataset.py",
        "_CURATED_QA _FORGET_PERSONS WPUDataset",
        Dataset=Dataset,
        Optional=Optional,
        logger=logging.getLogger(),
    )
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "llama3"))
    forget, retain = [reader.WPUDataset(tok, split=s) for s in ("forget", "retain")]
    rows = {(r["question"], r["answer"]): r for r in forget.data + retain.data}
    result = {"forget": len(forget), "retain": len(retain), "tested": len(rows)}
    forget.data = retain.data = list(rows.values())

    def active(row):
        return row["input_ids"][row["attention_mask"].bool()].tolist()

    result["mismatched"] = sum(
        mismatch(active(forget[i]), active(retain[i])) for i in range(len(rows))
    )
    return result


def obliviate():
    for name in (
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "added_tokens.json",
    ):
        cached_file(
            "survey/obliviate_tok/" + name, f"https://huggingface.co/{MODEL}/{name}"
        )
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "survey/obliviate_tok"))
    tok.pad_token = tok.eos_token
    wiki = data_file(
        "survey/obliviate_wiki.parquet", WIKI + "/documents/full-00000-of-00001.parquet"
    )
    pools = {
        "wiki": [x for x in pq.read_table(wiki)["document"].to_pylist() if len(x) > 50]
    }
    for split in (
        "forget01",
        "retain99",
        "forget05",
        "retain95",
        "forget10",
        "retain90",
    ):
        pools[split] = [r["question"] + ": " + r["answer"] for r in source(split)]

    # Start after QA serialization, before the retention path's 700-character cut.
    texts = list(dict.fromkeys(x for pool in pools.values() for x in pool))
    # Supply the observed union to the original Wikipedia reader in source order.
    data = SimpleNamespace(load_dataset=lambda *args, **kwargs: {"document": texts})
    reader = definitions(
        "obliviate",
        "main_tofu.py",
        "DocumentDataset prepare_prompts",
        Dataset=Dataset,
        datasets=data,
    )
    clipped = reader.prepare_prompts()
    assert clipped == [x[:700] for x in texts]
    ds = reader.DocumentDataset(texts, tok, padding="longest", max_length=1024)
    ids = {
        "forget": [ds[i]["input_ids"].tolist() for i in range(len(ds))],
        "distill": tok(texts, truncation=True, max_length=1024)["input_ids"],
        "wiki": tok(clipped)["input_ids"],
    }
    assert ids["forget"] == ids["distill"]
    distances = Counter()
    for x, full, short in zip(texts, ids["forget"], ids["wiki"], strict=True):
        if mismatch(full, short):
            assert len(x) > 700 and x in pools["wiki"]
            first = next(i for i, (a, b) in enumerate(zip(full, short)) if a != b)
            distances[len(short) - first] += 1
            if sum(distances.values()) == 1:
                print(
                    x[680:721], tok.convert_ids_to_tokens([full[first], short[first]])
                )
    outputs = {}
    for name, pool in pools.items():
        rendered = list(dict.fromkeys(x[:700] if name == "wiki" else x for x in pool))
        decoded = tok.batch_decode(tok(rendered)["input_ids"], skip_special_tokens=True)
        outputs[name] = {
            "distinct": len(rendered),
            "cue": sum("?: " in x for x in decoded),
            "over_700": sum(len(x) > 700 for x in set(pool)),
        }
    results = {}
    for split in ("01", "05", "10"):
        sources = ["forget" + split, "retain" + str(100 - int(split)), "wiki"]
        union = set().union(*(pools[k] for k in sources))
        indices = [i for i, x in enumerate(texts) if x in union]
        assert all(len(texts[i]) > 50 for i in indices)
        counts = {"tested": len(indices)}
        for a, b in combinations(ids, 2):
            counts[f"{a} vs {b}"] = sum(mismatch(ids[a][i], ids[b][i]) for i in indices)
        results[split] = counts
    return {
        "sources": outputs,
        "document_prefix": results,
        "first_difference_from_end": dict(sorted(distances.items())),
    }


if __name__ == "__main__":
    results = {"durableun": durableun(), "obliviate": obliviate()}
    print(results)
    with open(
        osp.join(osp.dirname(__file__), "document_readers_observed.json"), "w"
    ) as f:
        json.dump(results, f, indent=2)
        f.write("\n")
