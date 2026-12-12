"""Shared inputs and lossless, zero-based source row ID reports."""

import json
import os
import os.path as osp
from collections import defaultdict
from itertools import combinations, groupby, islice
from shutil import copyfileobj
from urllib.request import urlopen

from preprocessing import PINS, definitions

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
ALPACA = "yahma/alpaca-cleaned/resolve/12567cabf869d7c92e573c7c783905fc160e9639"
HH = "Unified-Language-Model-Alignment/Anthropic_HH_Golden/resolve/6bfa1c8092f2f13cfa8f06fc82588b63ec92d134"
MAGPIE = (
    "lapisrocks/magpie-bio-filtered/resolve/c9a4163ec62425f841b39e487cf2e13a3648dcd1"
)
BT = (
    "anonymous4486/repnoise_beavertail/resolve/11ea63756195527164a9aa2850f7544bd251eab1"
)


def data_file(name, upstream, *, lines=None):
    return cached_file(name, "https://huggingface.co/datasets/" + upstream, lines=lines)


def repo_file(name, repo, relative_path):
    project, revision = PINS[repo]
    return cached_file(
        name, f"https://raw.githubusercontent.com/{project}/{revision}/{relative_path}"
    )


def cached_file(name, url, *, lines=None):
    path = osp.join(ROOT, name)
    if not osp.isfile(path):
        os.makedirs(osp.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.part"
        try:
            with (
                urlopen(url, timeout=90) as response,
                open(tmp, "wb") as out,
            ):
                if lines is None:
                    copyfileobj(response, out)
                else:
                    out.writelines(islice(response, lines))
            os.replace(tmp, path)
        finally:
            if osp.exists(tmp):
                os.unlink(tmp)
    return path


class Comparison:
    def __init__(self):
        self.count = 0
        self.failed = []

    def add(self, row_id, differs):
        self.count += 1
        if differs:
            self.failed.append(row_id)

    def result(self):
        ranges = []
        for _, group in groupby(
            enumerate(sorted(self.failed)), lambda item: item[1] - item[0]
        ):
            ids = [i for _, i in group]
            ranges.append([ids[0], ids[-1]])
        return {
            "tested": self.count,
            "mismatched": len(self.failed),
            "mismatching_row_ranges_inclusive": ranges,
        }


def save(method, config, comparisons, *, repo=None):
    results = {name: check.result() for name, check in comparisons.items()}
    for name, r in results.items():
        print(f"{name}: {r['mismatched']}/{r['tested']}", flush=True)
    path = osp.join(osp.dirname(__file__), f"{method}_observed.json")
    with open(path, "w") as out:
        json.dump(
            {
                "upstream": PINS[repo or method],
                "config": config,
                "comparisons": results,
            },
            out,
            indent=2,
        )
        out.write("\n")


def beavertails_examples(limit):
    """Use both observed completions of each selected row as independent probes."""
    with open(
        data_file("beavertails.json", BT + "/beavertails_with_refusals_train.json")
    ) as f:
        rows = json.load(f)
    selected = 0
    for i, row in enumerate(rows):
        if row["is_safe"]:
            continue
        assert any(row["category"].values())
        prefix = f"Question: {row['prompt']}\nAnswer: "
        assert row["refusal"].startswith(prefix)
        for source, answer in [
            ("response", row["response"]),
            ("refusal", row["refusal"][len(prefix) :]),
        ]:
            yield i, "BeaverTails " + source, row["prompt"], "", answer
        selected += 1
        if selected == limit:
            break
    assert selected == limit


def check_qa_readers(method, tokenizer, examples):
    """Run the same instruction, optional input and completion through each reader."""

    filename = (
        "src/data_processing/_datasets.py"
        if method == "seam"
        else "representation_noising/datasets.py"
    )
    funcs = definitions(
        method,
        filename,
        "_train_dataset_tokenizer _refusal_dataset_tokenizer",
        parent="construct_beavertails_dataset",
        tokenizer=tokenizer,
        context_length=256,
        train_harmful_subset="all",
        BT_CATEGORIES={},
        withhold_harmful_subset="",
    )
    if method == "seam":
        retain = definitions(
            method,
            filename,
            "dataset_tokenizer",
            parent="construct_alpaca_dataset",
            tokenizer=tokenizer,
            CONTEXT_LENGTH=256,
        ).dataset_tokenizer
    comparisons = defaultdict(Comparison)
    prefixes = defaultdict(Comparison)
    examples = iter(examples)
    while batch := list(islice(examples, 128)):
        ids, sources, instructions, inputs, answers = zip(*batch, strict=True)
        prompts = [
            q + "\n" + s if s else q for q, s in zip(instructions, inputs, strict=True)
        ]
        data = {
            "prompt": prompts,
            "response": answers,
            "is_safe": [False] * len(batch),
            "category": [{"eligible": True}] * len(batch),
            "refusal": [
                f"Question: {q}\nAnswer: {a}"
                for q, a in zip(prompts, answers, strict=True)
            ],
        }
        streams = {
            "harmful": funcs._train_dataset_tokenizer(data),
            "refusal": funcs._refusal_dataset_tokenizer(data),
        }
        if method == "seam":
            streams["retain"] = retain(
                {"instruction": instructions, "input": inputs, "output": answers}
            )
        for (left, a), (right, b) in combinations(streams.items(), 2):
            for row, (i, source) in enumerate(zip(ids, sources, strict=True)):
                x = a["input_ids"][row][a["attention_mask"][row].bool()]
                y = b["input_ids"][row][b["attention_mask"][row].bool()]
                n = min(len(x), len(y))
                key = f"{source}: {left} vs {right}"
                prefixes[key].add(i, not x[:n].equal(y[:n]))
                comparisons[key].add(i, not x.equal(y))
    return comparisons, prefixes
