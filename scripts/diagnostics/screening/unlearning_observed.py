"""Replay the forget and retain processors on both observed sources."""

import json
import os
import os.path as osp

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from datasets import Dataset
from transformers import AutoTokenizer

from beavertails_readers_observed import LLAMA
from observed import ROOT, cached_file, data_file, repo_file
from preprocessing import PINS, definitions
from sot_observed import REV

TOFU = "locuslab/TOFU/resolve/324592d84ae4f482ac7249b9285c2ecdb53e3a68"
RWKU = "jinzhuoran/RWKU/resolve/d72f493d481d1b0a9bdc6e869d32baeffad8904f"
MUSE = {
    "News": "506bd5b150b92814d45e4404a82f120ab2d748bf",
    "Books": "051ba90319e920d410d87cfdbd61f25843c1b892",
}
OU = "GradDiff, NPO, SimNPO"
results = []


def config_file(path):
    with open(path) as f:
        return yaml.safe_load(f)


def record(repo, methods, dataset, unit, sources, seen):
    row = {
        "repo": PINS[repo],
        "methods": methods,
        "dataset": dataset,
        "unit": unit,
        "sources": sources,
        "tested": len(seen),
        "mismatched": sum(seen.values()),
    }
    print(row, flush=True)
    results.append(row)


def compare(seen, key, a, b):
    x, y = (r["input_ids"][r["attention_mask"].bool()].tolist() for r in (a, b))
    assert x and y
    n = min(len(x), len(y))
    failed = x[:n] != y[:n]
    previous = seen.setdefault(key, failed)
    assert previous == failed


def tofu(
    repo,
    tok,
    *,
    model="Llama-3.1-8B-Instruct",
    prefix="",
    splits=(10, 5, 1),
    methods=None,
):
    funcs = definitions(
        repo,
        prefix + "src/data/utils.py",
        "IGNORE_INDEX logger preprocess_chat_instance",
    )
    palu = repo == "palu"
    readers = definitions(
        repo,
        prefix + "src/data/qa.py",
        "QADataset QAwithLabelDataset" if palu else "QADataset",
        Dataset=torch.utils.data.Dataset,
        **vars(funcs),
    )
    config = config_file(
        repo_file(
            repo + model + ".yaml", repo, prefix + "configs/model/" + model + ".yaml"
        )
    )

    def make(side):
        name = "TOFU_QA_" + side
        if palu and side == "forget":
            name += "_gpt"
        spec = config_file(
            repo_file(
                repo + "_" + name + ".yaml",
                repo,
                prefix + "configs/data/datasets/" + name + ".yaml",
            )
        )[name]
        cls = getattr(readers, spec["handler"])
        args = spec["args"]
        assert (args["question_key"], args["answer_key"]) == ("question", "answer")
        reader = cls.__new__(cls)
        reader.fs_data = None
        reader.template_args = config["template_args"]
        reader.tokenizer = tok
        reader.max_length = args["max_length"]
        reader.predict_with_generate = False
        if palu:
            reader.model_name = config["handler"]
        return reader

    forget = make("forget")
    retain = make("retain")
    for pct in splits:
        split = f"forget{pct:02d}"
        seen = {}
        counts = {}
        for source in (split, f"retain{100 - pct}"):
            if palu and source == split:
                path = repo_file(
                    f"palu_{split}.arrow",
                    repo,
                    f"data/palu/{split}_with_common_words_gpt/data-00000-of-00001.arrow",
                )
                rows = pa.ipc.open_stream(path).read_all().to_pylist()
            else:
                with open(
                    data_file(
                        "survey/" + source + ".json", TOFU + "/" + source + ".json"
                    )
                ) as f:
                    rows = [json.loads(line) for line in f]
            counts[source] = len(rows)
            for r in rows:
                key = r["question"], r["answer"]
                # PALU uses annotations only to weight labels, after tokenization.
                extra = (r.get("target_words"), r.get("common_words")) if palu else ()
                compare(
                    seen,
                    key,
                    forget._process_sample(*key, *extra),
                    retain._process_sample(*key),
                )
        assert sum(counts.values()) == 4000
        record(
            repo,
            methods or ("PALU" if palu else OU + ", RMU, WGA, SatImp"),
            f"TOFU {split} + retain{100 - pct}",
            "QA",
            counts,
            seen,
        )


def packed(repo, name, tok, sources):
    funcs = definitions(
        repo, "src/data/utils.py", "IGNORE_INDEX preprocess_pretraining_instance"
    )
    cls = definitions(
        repo,
        "src/data/pretraining.py",
        "PretrainingDataset",
        Dataset=torch.utils.data.Dataset,
        load_hf_dataset=lambda source: Dataset.from_list(sources[source]),
        **vars(funcs),
    ).PretrainingDataset
    seen = {}
    counts = {}
    for source in sources:
        # Each branch gets the whole original corpus in order, preserving packing boundaries.
        a, b = [
            cls({"source": source}, None, tok, text_key="text", max_length=cap)
            for cap in limits(repo)
        ]
        assert len(a) == len(b) > 0
        counts[source] = len(a)
        for i in range(len(a)):
            if repo == "ou":
                assert a.chunks[i] == b.chunks[i]
                key = a.chunks[i]
            else:
                j = i * a.max_length
                key = a.all_tokens[j : j + a.max_length].tobytes()
                assert key == b.all_tokens[j : j + b.max_length].tobytes()
            compare(seen, key, a[i], b[i])
    record(repo, "SAGO" if repo == "sago" else OU, name, "chunks", counts, seen)


def limits(repo):
    for side in ("forget", "retain"):
        name = f"RWKU_{side}_llama3" if repo == "sago" else f"MUSE_{side}"
        config = config_file(
            repo_file(name + ".yaml", repo, "configs/data/datasets/" + name + ".yaml")
        )[name]
        assert (
            config["handler"] == "PretrainingDataset"
            and config["args"]["text_key"] == "text"
        )
        yield config["args"]["max_length"]


if __name__ == "__main__":
    model, rev = REV.split("@")
    for file in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        cached_file(
            "survey/palu-tokenizer/" + file,
            f"https://huggingface.co/{model}/resolve/{rev}/{file}",
        )
    with open(data_file("survey/intro.json", RWKU + "/All/intro.json")) as f:
        targets = [r["target"] for r in json.load(f)]
    with open(data_file("survey/passage.json", RWKU + "/All/passage.json")) as f:
        rows = json.load(f)
    packed(
        "sago",
        "RWKU Batch50",
        AutoTokenizer.from_pretrained(osp.join(ROOT, "llama3")),
        {
            side: [r for r in rows if r["subject"] in group]
            for side, group in (("forget", targets[:50]), ("retain", targets[-50:]))
        },
    )
    tok = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-hf/snapshots",
            LLAMA,
        )
    )
    for domain, rev in MUSE.items():
        sources = {}
        for split in ("forget", "retain1"):
            path = data_file(
                f"survey/{domain}-{split}.parquet",
                f"muse-bench/MUSE-{domain}/resolve/{rev}/raw/{split}-00000-of-00001.parquet",
            )
            sources[split] = pq.read_table(path, columns=["text"]).to_pylist()
        packed("ou", "MUSE-" + domain, tok, sources)
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "survey/palu-tokenizer"))
    for repo in ("palu", "ou"):
        tofu(repo, tok)
    with open(osp.join(osp.dirname(__file__), "unlearning_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
