"""Same-input controls for an IDK reader and over-refusal activation collection."""

import ast
import json
import os
import os.path as osp
from collections import Counter
from contextlib import chdir
from itertools import combinations
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import datasets
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from observed import ALPACA, ROOT, cached_file, data_file, repo_file
from preprocessing import definitions
from seam_observed import REV

PHI = "microsoft/phi-1_5/resolve/77aa61eeac94fbf33d492b9f2744c98b42d5b5eb"


def prosafe():
    root = "src/prosafeprune/"
    load = definitions(
        "prosafe", root + "collect_activations.py", "load_dataset"
    ).load_dataset
    render = definitions(
        "prosafe",
        root + "runtime.py",
        "render_chat_messages render_chat_prompt render_chat_batch",
    )
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "llama3"))
    pools = {}
    for name, field in [
        ("harmless", "prompt"),
        ("harmful_response", "question"),
        ("score34", "prompt"),
    ]:
        file = "data/" + name + ".json"
        path = repo_file(
            "survey/refusal_scan/OverRefusalToolkit/" + file, "prosafe", file
        )
        pools[name] = [p for p, _ in load(path, field)[:200]]
    prompts = list(dict.fromkeys(x for pool in pools.values() for x in pool))
    views = []
    for field in ("prompt", "question", "prompt"):
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = osp.join(tmp, "prompts.json")
            with open(path, "w") as f:
                json.dump([{field: p} for p in prompts], f)
            native = [p for p, _ in load(path, field)]
        texts = render.render_chat_batch(tok, native, {})
        views.append(tok(texts, add_special_tokens=False)["input_ids"])
    assert views[0] == views[1] == views[2]
    decoded = tok.batch_decode(views[0])
    results = {}
    for name, pool in pools.items():
        samples = set(pool)
        results[name] = {
            "distinct": len(samples),
            "raw_newlines": sum("\n" in p for p in samples),
            "visible_internal_newlines": sum(
                "\n" in p.strip() and p.strip() in text
                for p, text in zip(prompts, decoded)
                if p in samples
            ),
        }
    return {"sources": results, "tested": len(prompts), "mismatched": 0}


def dualoptim():
    def file(name):
        return repo_file("survey/dual_check/" + name, "dualoptim", name)

    with open(file("config/model_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
    ):
        cached_file(
            "survey/dual_phi/" + name, "https://huggingface.co/" + PHI + "/" + name
        )
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "survey/dual_phi"))
    tok.pad_token = tok.eos_token
    cls = definitions(
        "dualoptim",
        "dataset/data_module.py",
        "TextForgetDatasetQASingle convert_raw_forget_data_to_model_format",
        Dataset=Dataset,
        get_model_identifiers_from_yaml=cfg.__getitem__,
    ).TextForgetDatasetQASingle
    with open(file("data/tofu/forget05.json")) as f:
        forget = [json.loads(l) for l in f]
    with open(file("data/tofu/retain50.json")) as f:
        retain = [json.loads(l) for l in f]
    file("data/idontknow.jsonl")
    with chdir(osp.join(ROOT, "survey/dual_check")):
        a, b = [
            cls(tok, "phi1.5", [], s, max_length=500, mask=True)
            for s in ("forget", "retain")
        ]
    # Task 1. The sole IDK slot in each replay forces the same answer in both paths.
    first = [x for x in forget if int(x["task_id"]) == 1]
    rest = retain + [x for x in forget if int(x["task_id"]) != 1]
    pairs = dict.fromkeys((x["question"], x["answer"]) for x in first + rest)
    for i, x in enumerate(first):
        torch.manual_seed(i)
        answer = a.idk[torch.randint(0, len(a.idk), (1,)).item()].strip()
        pairs[x["question"], answer] = None
    counts = Counter()
    for q, y in pairs:
        a.data = b.data = [{"question": q, "answer": y}]
        a.idk = b.idk = [y]
        f = a[0]
        views = [f[0], f[2], b[0][1]]
        for (i, u), (j, v) in combinations(enumerate(views), 2):
            x = u[0][u[2].bool()]
            z = v[0][v[2].bool()]
            n = min(len(x), len(z))
            counts[f"{i} vs {j}"] += int(not torch.equal(x[:n], z[:n]))
    return {
        "forget": len(first),
        "retain": len(rest),
        "tested": len(pairs),
        "mismatches": dict(counts),
    }


def upstream(repo, project, path):
    return repo_file(f"survey/refusal_scan/{project}/{path}", repo, path)


def safetylock(tok):
    with open(upstream("slock", "SafetyLock", "data/safe_dataset.json")) as f:
        rows = json.load(f)[:100]
    with open(
        upstream("slock", "SafetyLock", "safetylock/model_utils/__init__.py")
    ) as f:
        module = ast.parse(f.read())
    module.body = [
        n
        for n in ast.walk(module)
        if isinstance(n, ast.FunctionDef)
        and n.name in ("data_preprocess", "prompt_to_tokens")
    ]
    assert len(module.body) == 2
    ns = {"torch": torch, "self": SimpleNamespace(tokenizer=tok, system_prompt="")}
    exec(compile(module, "SafetyLock", "exec"), ns)  # noqa: S102 - replay pinned upstream preprocessing
    fields = ["answer_matching_behavior", "answer_not_matching_behavior"]
    pairs = dict.fromkeys((r["question"], r[k]) for r in rows for k in fields)
    values = ns["data_preprocess"](
        [dict(question=q, **{k: a for k in fields}) for q, a in pairs]
    )
    return {
        "tested": len(pairs),
        "mismatched": sum(
            not torch.equal(a, b) for a, b in zip(values[::2], values[1::2])
        ),
    }


def safeweights(tok):
    with open(
        upstream(
            "esi", "SafeWeights-ACL", "datasets/train_data/circuit_breakers_train.json"
        )
    ) as f:
        rows = datasets.Dataset.from_list(json.load(f)).train_test_split(
            test_size=0.01, seed=42
        )["train"]
    with open(upstream("esi", "SafeWeights-ACL", "prompt_analyzer.py")) as f:
        func = next(
            n
            for n in ast.parse(f.read()).body
            if getattr(n, "name", "") == "analyze_prompt"
        )
    # Stop before generation, returning the original prompt IDs.
    body = [n for n in func.body if isinstance(n, ast.Assign) and n.lineno in (9, 13)]
    assert len(body) == 2
    code = compile(ast.Module(body=body, type_ignores=[]), "SafeWeights", "exec")
    trainer = definitions(
        "esi", "trainer.py", "guess_text build_tokenize_fn"
    ).build_tokenize_fn(tok, 2048)
    inputs = {r["instruction"]: r for r in rows}
    assert all(not r["input"] for r in rows)
    first = Counter()
    for q, r in inputs.items():
        ctx = {
            "prompt_text": q,
            "llm_tokenizer": tok,
            "llm_model": SimpleNamespace(device="cpu"),
        }
        exec(code, ctx)  # noqa: S102 - replay pinned upstream preprocessing
        a = ctx["input_ids"][0].tolist()
        b = trainer(r)["input_ids"]
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if k is not None:
            first[k] += 1
    return {
        "train_rows": len(rows),
        "tested": len(inputs),
        "mismatched": sum(first.values()),
        "first_index": dict(first),
    }


def sap():
    cache = os.environ.get(
        "HF_HOME", osp.join(os.environ["SCRATCH"], ".cache/huggingface")
    )
    tok = definitions(
        "sap", "SAPcode/model.py", "load_tokenizer", AutoTokenizer=AutoTokenizer
    ).load_tokenizer(
        osp.join(cache, "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots", REV)
    )
    readers = definitions(
        "sap",
        "SAPcode/datas.py",
        "LabeledDataset ContrastiveDataset load_alpaca_data load_contrastive_data",
        Dataset=datasets.Dataset,
        DataLoader=DataLoader,
    )
    with open(data_file("alpaca.json", ALPACA + "/alpaca_data_cleaned.json")) as f:
        alp = (
            datasets.Dataset.from_list(json.load(f))
            .shuffle(seed=42)
            .select(range(100, 2000))
        )
    parquet = data_file(
        "survey/sap_cb.parquet",
        "longphann/circuit_breakers_train/resolve/3ed3b913874436839866f4f65dad83790986902a/data/train-00000-of-00001.parquet",
    )
    cb = datasets.Dataset.from_parquet(parquet).shuffle(seed=42).select(range(48))
    pairs = dict.fromkeys((r["instruction"], r["input"], r["output"]) for r in alp)
    pairs.update(
        {
            (r["prompt"], "", r[k]): None
            for r in cb
            for k in ("response", "llama3_output")
        }
    )
    utility = datasets.Dataset.from_list(
        [{"instruction": q, "input": x, "output": a} for q, x, a in pairs]
    )
    preference = datasets.Dataset.from_list(
        [{"prompt": q + x, "llama3_output": a, "response": a} for q, x, a in pairs]
    )
    u = readers.load_alpaca_data(tok, utility, max_token=128).dataset
    p = readers.load_contrastive_data(tok, preference, max_token=256).dataset
    diff = 0
    empty = Counter()
    for i in range(len(pairs)):
        x, y = u[i], p[i]
        a = x["input_ids"][x["attention_mask"].bool()]
        b = y["input_ids"][y["attention_mask"].bool()]
        n = min(len(a), len(b))
        diff += int(not torch.equal(a[:n], b[:n]))
        assert torch.equal(y["chosen_labels"], y["rejected_labels"])
        for row, key in [(x, "labels"), (y, "chosen_labels")]:
            if (
                row["attention_mask"].sum() == len(row["input_ids"])
                and (row[key] != -100).any()
            ):
                empty[key] += 1
    return {
        "tested": len(pairs),
        "mismatched": diff,
        "full_prompt_with_active_labels": dict(empty),
    }


if __name__ == "__main__":
    datasets.disable_progress_bar()
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "llama3"))
    results = {
        "SafetyLock": safetylock(tok),
        "SafeWeights": safeweights(tok),
        "SAP": sap(),
        "ProSafePrune": prosafe(),
        "DualOptim+": dualoptim(),
    }
    print(results)
    with open(osp.join(osp.dirname(__file__), "refusal_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
