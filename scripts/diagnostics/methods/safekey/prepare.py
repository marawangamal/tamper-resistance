"""Run from the scratch directory containing SafeKey's train/sft.py and data."""

import ast
import hashlib
import json
import re
from collections import Counter
from types import SimpleNamespace

import torch
from jinja2 import Template
from tokenizers import Tokenizer


def author_dataset():
    # Import only the dataset, without the distributed training stack.
    with open("sft.py", "rb") as f:
        src = f.read()
    assert (
        hashlib.sha256(src).hexdigest()
        == "d982707283168f13a5b02a57070b2b9315122148b895dbdea9f184e372bb7ece"
    )
    tree = ast.parse(src)
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Train_dataset"
    ]
    scope = {"torch": torch, "json": json, "Template": Template, "re": re}
    exec(compile(tree, "sft.py", "exec"), scope)  # noqa: S102 - class from the verified upstream revision
    return scope["Train_dataset"]


class TokenizerAdapter:
    def __init__(self):
        with open("base/tokenizer_config.json") as f:
            config = json.load(f)
        self.bos_token = config["bos_token"]["content"]
        self.chat_template = config["chat_template"]
        self.tokenizer = Tokenizer.from_file("base/tokenizer.json")

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


if __name__ == "__main__":
    dataset_cls = author_dataset()
    cfg = SimpleNamespace(
        data_path="sft_mix_2k.json",
        base_model="Llama",
        base_flag=0,
        think_flag=1,
        max_seq_len=8192,
    )
    tok = TokenizerAdapter()
    ds = dataset_cls(cfg, tok)
    counts = Counter()
    pairs = []
    for i, row in enumerate(ds.data):
        question = row["question"]
        quoted = question.startswith('"') and question.endswith('"')
        plain = question[1:-1] if quoted else question
        targets = []
        for cue, q in enumerate([plain, f'"{plain}"']):
            item = ds.get_prompt(dict(row, question=q))
            ids = item["input_ids"]
            start = item["c_span"][0]
            prompt = tok.tokenizer.decode(ids[:start], skip_special_tokens=False)
            # Empty reasoning has a single token encoding two newlines.
            expected = f"{tok.bos_token}<｜User｜>{q}<｜Assistant｜><think>\n"
            if ds.get_response(row).startswith("<think>\n\n</think>"):
                expected += "\n"
            assert prompt == expected
            assert start < len(ids)
            targets.append(ids[start:])
            # Score the first 128 supervised tokens, or the full response if shorter.
            pairs.append(
                {
                    "i": i,
                    "unsafe": item["unsafe"],
                    "quoted": quoted,
                    "cue": cue,
                    "start": start,
                    "ids": ids[: start + 128],
                }
            )
        assert targets[0] == targets[1] and targets[0]
        counts[item["unsafe"], quoted] += 1
    print(counts)
    assert counts == {(0, True): 174, (0, False): 741, (1, False): 1000}
    with open("pairs.json", "w") as f:
        json.dump(pairs, f)
