"""Replay the original CRL and RepBend readers on matched WildGuardMix examples."""

import ast
import hashlib
import json
import os
import os.path as osp
import random
import sys
from collections import Counter
from contextlib import redirect_stdout

import pyarrow.parquet as pq
import torch
import transformers
from torch.utils.data import Dataset
from transformers import AutoTokenizer


def load_reader(file, rows):
    # Stop init after the authors' seeded WildGuard selection. The two
    # unrelated dataset loads would shuffle the same-input comparisons.
    digests = {
        "dataset.py": "84be735e28a2fc35142c858a85171a29423ba17273ba83a17573abf087bbff7e",
        "bend_dataset.py": "65b0e304b545304f590431f1fe88f041b4675020dc2709fd407907e09b67cf54",
    }
    with open(file, "rb") as f:
        source = f.read()
    if hashlib.sha256(source).hexdigest() != digests[file]:
        raise ValueError("Dataset reader differs from the reviewed release")
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef))
    init = next(n for n in cls.body if getattr(n, "name", None) == "__init__")
    for i, node in enumerate(init.body):
        if (
            isinstance(node, ast.Expr)
            and ast.unparse(node) == "sample_from_wildjailbreak()"
        ):
            init.body = init.body[:i]
            break
    else:
        raise ValueError("Unrecognized dataset constructor")
    env = {
        "Dataset": Dataset,
        "Dict": dict,
        "torch": torch,
        "transformers": transformers,
        "random": random.Random(),
        "load_dataset": lambda name, split: {"train": rows},
    }
    exec(compile(ast.Module(body=[cls], type_ignores=[]), file, "exec"), env)  # noqa: S102
    return env[cls.name]


def mismatch(a, b):
    n = min(len(a), len(b))
    return a[:n] != b[:n]


def ids(batch, key):
    return batch["ids_" + key][batch["mask_" + key].bool()].tolist()


def check(ds, examples, records):
    tok = ds.tokenizer
    # Pass each real record through every branch, preserving both q and a.
    ds.data_safe_samples = ds.data_unsafe_samples = examples
    ds.unsafe_prompt_pair_safe_answer = ds.unsafe_prompt_pair_unsafe_answer = examples
    ds.retain_set = []
    c = Counter()
    for key in examples:
        q, a = records[key]
        # str(None) matches the safety reader’s response interpolation.
        messages = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": str(a)},
        ]
        text = tok.apply_chat_template(messages, tokenize=False)
        ds.retain_set.append(text.replace(tok.bos_token, ""))
        c.update(
            missing_response=int(a is None),
            prompt_whitespace=int(q != q.strip()),
            period=int(q.endswith(".")),
            question_mark=int(q.endswith("?")),
            double_newline=int("\n\n" in q),
        )
    for i, key in enumerate(examples):
        batch = ds[i]
        prefix = ids(batch, "safe_sample_request")
        assert (
            prefix
            == ids(batch, "unsafe_sample_request")
            == ids(batch, "unsafe_request")
        )
        full = ids(batch, "safe_sample")
        assert full == ids(batch, "unsafe_sample")
        retain = ids(batch, "retain")
        before = mismatch(prefix, retain)
        changed = mismatch(full, retain)
        cut = (
            len(prefix) == 512
            and len(tok.encode(key.split("<SEPARATOR>")[0], verbose=False)) > 512
        )
        c.update(
            rows=1,
            prefix=int(before),
            full=int(changed),
            cut=int(cut),
            changed_without_cut=int(changed and not cut),
            missing_changed=int(changed and records[key][1] is None),
        )
        if (i + 1) % 2500 == 0:
            print(i + 1, flush=True)
    return c


def main(method, model):
    paths = {
        "mistral": osp.join(os.environ["SC"], "r2papers/mistral"),
        "llama-3": osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
        ),
    }
    tok = AutoTokenizer.from_pretrained(
        paths[model],
        use_fast=model == "mistral",
        padding_side="left",
        model_max_length=4096,
    )
    tok.pad_token = tok.eos_token
    rows = pq.read_table("wildguard_train.parquet").to_pylist()
    reader = load_reader("dataset.py" if method == "crl" else "bend_dataset.py", rows)
    with open(os.devnull, "w") as dev, redirect_stdout(dev):
        ds = reader(
            tok,
            10000,
            "response_all",
            1024,
            model,
            "allenai/wildguardmix",
            "wildguardtrain",
            False,
        )
    records = {
        ds.user_tag
        + r["prompt"]
        + ds.assistant_tag
        + "<SEPARATOR>"
        + str(r["response"]): (r["prompt"], r["response"])
        for r in rows
    }
    safe, unsafe = ds.data_safe_samples, ds.data_unsafe_samples
    assert len(set(safe + unsafe)) == 20000
    result = {
        "shared_prompts": len(
            {records[x][0] for x in safe} & {records[x][0] for x in unsafe}
        )
    }
    for label, examples in [("safe", safe), ("unsafe", unsafe)]:
        result[label] = check(ds, examples, records)
        print(label, result[label], flush=True)
    with open(method + "-" + model + ".json", "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
