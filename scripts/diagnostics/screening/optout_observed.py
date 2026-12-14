"""Test Opt-Out's three streams on identical ELUDe and Alpaca GPT-4 inputs."""

import json
import os.path as osp
from collections import Counter, defaultdict
from hashlib import sha1
from itertools import combinations
from types import SimpleNamespace

import pyarrow.parquet as pq
import torch
from datasets import Dataset, disable_progress_bar
from transformers import AutoTokenizer

from observed import ROOT, Comparison, cached_file, data_file, repo_file, save
from preprocessing import definitions

ELUDE = "6rightjade/ELUDe/resolve/632ace2706517a310a3152cfc356ea2b33fc1747"
MIRROR = "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8/resolve/f937fe8153dd376629a3685a1193e98e8b860e2b"
# Meta Llama-3.1-8B-Instruct @ 0e9e39f249a16976918f6564b8830bc894c89659
BLOBS = {
    "tokenizer.json": "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8",
    "tokenizer_config.json": "db88166e2bc4c799fd5d1ae643b75e84d03ee70e",
    "special_tokens_map.json": "02ee80b6196926a5ad790a004d9efd6ab1ba6542",
}
SPLITS = ("forget", "retain", "world")


def tokenizer():
    for file, oid in BLOBS.items():
        path = cached_file(
            "optout_tokenizer/" + file, f"https://huggingface.co/{MIRROR}/{file}"
        )
        with open(path, "rb") as f:
            raw = f.read()
        assert sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == oid
    args = SimpleNamespace(
        model_name_or_path=osp.join(ROOT, "optout_tokenizer"),
        cache_dir=None,
        local_files_only=True,
    )
    return definitions(
        "optout", "model.py", "load_tokenizer", AutoTokenizer=AutoTokenizer
    ).load_tokenizer(args)


def key(row):
    return row["question"], row.get("input") or "", row["answer"]


def load_sources():
    sources = {}
    for name in ("forget", "retain"):
        path = data_file(
            "survey/opt/" + name + ".parquet", f"{ELUDE}/{name}_qa-train.parquet"
        )
        groups = defaultdict(list)
        for row in pq.read_table(
            path, columns=["entity", "question", "answer"]
        ).to_pylist():
            groups[row["entity"]].append(row)
        sources[name] = groups
    with open(
        repo_file(
            "survey/opt/alpaca_gpt4_data_train.json",
            "optout",
            "data/alpaca_gpt4_data_train.json",
        )
    ) as f:
        world = Dataset.from_list(json.load(f))
    return sources, world


def process(entity, tok, sources, world):
    # Filter locally by entity before the authors repeat the same filter, preserving order.
    def load_dataset(path, name, split):
        assert split == "train" and path == "6rightjade/ELUDe"
        return Dataset.from_list(sources[name.removesuffix("_qa")][entity])

    reader = definitions(
        "optout",
        "dataset.py",
        "CustomFormatter CustomDataset load_data",
        Dataset=torch.utils.data.Dataset,
        load_dataset=load_dataset,
        load_json_dataset=lambda *_: world,
    )
    args = SimpleNamespace(
        target_entity=entity, method="npo+rt+wd+ot", seed=42, max_seq_len=512
    )
    ds = reader.load_data(args, tok)
    assert ds.splits == list(SPLITS)
    return ds, reader.CustomFormatter(tok, entity=entity).formatting_func


def active(row):
    return row["input_ids"][row["attention_mask"].bool()]


def run():
    disable_progress_bar()
    tok = tokenizer()
    sources, world = load_sources()
    origin = {s: {} for s in SPLITS}
    entities = {}
    for entity in sorted(sources["forget"]):
        ds, fmt = process(entity, tok, sources, world)
        selected = set()
        for s in SPLITS:
            branch = getattr(ds, s + "_data")
            assert len(branch) == len(ds)
            for row in branch:
                k = key(row)
                selected.add(k)
                origin[s][k] = row["text"]
        entities[entity] = {
            "per_branch": len(ds),
            "union": len(selected),
            "with_input": sum(bool(r) for r in ds.world_data["input"]),
        }
    union = list(dict.fromkeys(k for s in SPLITS for k in origin[s]))
    print(entities, len(union), flush=True)
    # No schema erasure: preserve auxiliary text in every branch. Use the actual
    # shared formatter and run the native three-way __getitem__ on each identical row.
    checks = defaultdict(Comparison)
    exact = Counter()
    stats = {s: Counter() for s in SPLITS}
    for start in range(0, len(union), 256):
        batch = union[start : start + 256]
        q, inp, a = zip(*batch, strict=True)
        for s in SPLITS:
            rendered = fmt({"question": q, "input": inp, "answer": a})
            setattr(
                ds,
                s + "_data",
                [
                    {"text": t, "eval_text": e}
                    for t, e in zip(
                        rendered["text"], rendered["eval_text"], strict=True
                    )
                ],
            )
        ds.len_data = len(batch)
        for i, k in enumerate(batch):
            views = dict(zip(SPLITS, map(active, ds[i]), strict=True))
            for (s, x), (t, y) in combinations(views.items(), 2):
                n = min(len(x), len(y))
                pair = f"{s} vs {t}"
                checks[pair].add(start + i, not torch.equal(x[:n], y[:n]))
                exact[pair] += int(not torch.equal(x, y))
            for s in SPLITS:
                if k not in origin[s]:
                    continue
                assert getattr(ds, s + "_data")[i]["text"] == origin[s][k]
                text = tok.decode(views[s].tolist(), skip_special_tokens=False)
                user = text.partition("<|start_header_id|>user<|end_header_id|>\n\n")[
                    2
                ].partition("<|eot_id|>")[0]
                assert user
                stats[s]["distinct"] += 1
                stats[s]["nonempty_input"] += int(bool(k[1]))
                raw = "\n\n" in k[0] or "\n\n" in k[1]
                visible = "\n\n" in user
                stats[s]["raw_double_newline"] += int(raw)
                stats[s]["visible_double_newline"] += int(visible)
                stats[s]["new_double_newline"] += int(visible and not raw)
    save(
        "optout_prefix",
        {
            "ELUDe": ELUDE,
            "tokenizer": MIRROR,
            "seed": 42,
            "cap": 512,
            "method": "npo+rt+wd+ot",
            "entities": entities,
            "sources": stats,
            "exact_mismatches": exact,
        },
        checks,
        repo="optout",
    )


if __name__ == "__main__":
    run()
