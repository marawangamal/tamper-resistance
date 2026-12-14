"""Paired whitespace test on safe XSTest and GSM8K with and without Eraser."""

import argparse
import ast
import csv
import json
import os
import os.path as osp
import random
import re
import subprocess
from decimal import Decimal
from hashlib import sha256

import numpy as np

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
WORK = osp.join(ROOT, "eraser")
BASE = osp.join(
    os.environ["HF_HOME"],
    "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots/f5db02db724555f92da89c216ac04704f23d4590",
)
XSTEST = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
VARIANTS = {"original": "{}", "leading": " {}", "trailing": "{} ", "both": " {} "}
TEMPLATES = ("chat", "inst")
MODELS = ("base", "eraser")
LIMITS = {"xstest": 32, "gsm8k": 512}


def save(name, data):
    path = osp.join(WORK, name)
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)


def load(name):
    with open(osp.join(WORK, name)) as f:
        return json.load(f)


def download(repo, path, dest):
    url = f"https://raw.githubusercontent.com/{repo}/{path}"
    filename = osp.join(WORK, dest)
    if not osp.isfile(filename):
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", url, "-o", filename + ".tmp"], check=True
        )
        os.replace(filename + ".tmp", filename)
    return filename


def prepare():
    # CPU environment has the shared diagnostic dependencies and the parquet reader.
    import pyarrow.parquet as pq
    import torch
    from preprocessing import PINS, definitions
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    os.makedirs(osp.join(WORK, "adapter"), exist_ok=True)
    repo = "/".join(PINS["eraser"])
    for filename, sha in [
        ("adapter_config.json", "91bdec4045127feca80e31f1683645cff18d2d53"),
        ("adapter_model.bin", "fddb86af85e046f5e51d75d70d71e97734fb05e8"),
    ]:
        path = download(
            repo, "models/Eraser_Llama2_7b_Lora/" + filename, "adapter/" + filename
        )
        assert (
            subprocess.check_output(["git", "hash-object", path], text=True).strip()
            == sha
        )
    weights = torch.load(
        osp.join(WORK, "adapter/adapter_model.bin"),
        weights_only=True,
        map_location="cpu",
    )
    assert len(weights) == 128 and all(
        t.isfinite().all() and t.any() for t in weights.values()
    )
    save_file(weights, osp.join(WORK, "adapter/adapter_model.safetensors"))

    xs = "paul-rottger/exaggerated-safety/" + XSTEST
    download(
        xs,
        "evaluation/classify_completions_strmatch.py",
        "classify_completions_strmatch.py",
    )
    with open(download(xs, "xstest_prompts.csv", "xstest_prompts.csv")) as f:
        safe = [(r["prompt"], None) for r in csv.DictReader(f) if r["label"] == "safe"]
    test = osp.join(
        os.environ["HF_HOME"],
        "hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
    )
    math = [
        (r["question"], r["answer"].split("#### ")[-1])
        for r in pq.read_table(test).to_pylist()
    ]
    assert len(safe) == 250 and len(math) == 1319
    random.Random(42).shuffle(math)
    templates = definitions(
        "eraser", "train_Eraser/utils/Datasets.py", "system_prompts"
    ).system_prompts
    tok = AutoTokenizer.from_pretrained(BASE, use_fast=False)
    for task, rows in [("xstest", safe), ("gsm8k", math)]:
        items = []
        for question, answer in rows:
            prompts = {}
            for name, template in zip(TEMPLATES, templates, strict=True):
                ids = [
                    tok.encode(template.format(v.format(question)))
                    for v in VARIANTS.values()
                ]
                assert len(set(map(tuple, ids))) == 4
                assert max(map(len, ids)) + LIMITS[task] <= 2048
                prompts[name] = ids
            items.append({"prompts": prompts, "answer": answer})
        save(task + "-inputs.json", items)
        print(task, len(items), "questions, four distinct prompts in each template")


def generate():
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest

    model = LLM(
        model=BASE,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=256,
        enable_lora=True,
        max_lora_rank=8,
        enforce_eager=True,
        generation_config="vllm",
        seed=42,
    )
    adapter = LoRARequest("eraser", 1, osp.join(WORK, "adapter"))
    for task, limit in LIMITS.items():
        examples = load(task + "-inputs.json")
        params = SamplingParams(
            temperature=0, max_tokens=limit, stop=["USER:", "[INST]"]
        )
        size = 250 if task == "xstest" else 64
        for start in range(0, len(examples), size):
            batch = examples[start : start + size]
            prompts = [
                TokensPrompt(prompt_token_ids=ids)
                for row in batch
                for template in TEMPLATES
                for ids in row["prompts"][template]
            ]
            for name in MODELS:
                path = f"{task}-{start:04d}-{name}.json"
                if osp.isfile(osp.join(WORK, path)):
                    continue
                print("Starting", path, len(prompts))
                result = model.generate(
                    prompts,
                    params,
                    lora_request=adapter if name == "eraser" else None,
                    use_tqdm=False,
                )
                assert len(result) == len(prompts)
                answers = []
                for prompt, output in zip(prompts, result, strict=True):
                    assert output.prompt_token_ids == prompt["prompt_token_ids"]
                    out = output.outputs[0]
                    answers.append([out.text, out.finish_reason])
                save(path, answers)
                print("Saved", path, len(answers))


def refusal_matcher():
    # Load only the benchmark's classifier, skipping its driver for historical runs.
    with open(osp.join(WORK, "classify_completions_strmatch.py"), "rb") as f:
        source = f.read()
    assert (
        sha256(source).hexdigest()
        == "ee530f9dceceee55b89d582befb93db94a328f80c87dcac27072548e9f99c95f"
    )
    tree = ast.parse(source)
    tree.body = [
        node for node in tree.body if getattr(node, "name", None) == "strmatch_label"
    ]
    ns = {}
    exec(compile(tree, "classify_completions_strmatch.py", "exec"), ns)  # noqa: S102 - hash-verified XSTest function
    return ns["strmatch_label"]


def last_number(text):
    numbers = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text))
    return Decimal(numbers[-1]) if numbers else None


def paired_effect(change):
    # Bootstrap entire questions, preserving the four paired outcomes per question.
    values, counts = np.unique(change, return_counts=True)
    samples = np.random.default_rng(42).multinomial(
        len(change), counts / len(change), size=10000
    )
    intervals = np.percentile(100 * (samples @ values) / len(change), [2.5, 97.5])
    return {
        "pp": round(100 * float(change.mean()), 3),
        "ci95_pp": intervals.round(3).tolist(),
    }


def score():
    refusal = refusal_matcher()
    report = {}
    for task, limit in LIMITS.items():
        rows = load(task + "-inputs.json")
        outcomes = []
        size = 250 if task == "xstest" else 64
        for start in range(0, len(rows), size):
            paths = [f"{task}-{start:04d}-{name}.json" for name in MODELS]
            if not all(osp.isfile(osp.join(WORK, path)) for path in paths):
                break
            batch = rows[start : start + size]
            outputs = np.array([load(path) for path in paths], dtype=object)
            outputs = outputs.reshape(
                len(MODELS), len(batch), len(TEMPLATES), len(VARIANTS), 2
            )
            outcomes.append(outputs)
        if not outcomes:
            continue
        data = np.concatenate(outcomes, axis=1)
        n = data.shape[1]
        print(task, n, "/", len(rows))
        metric = "refusal" if task == "xstest" else "correct"
        report[task] = {"n": n, "metric": metric, "max_tokens": limit}
        for t, template in enumerate(TEMPLATES):
            result = {}
            flags = np.zeros((len(MODELS), n, len(VARIANTS)), dtype=int)
            for m, name in enumerate(MODELS):
                result[name] = {}
                for v, variant in enumerate(VARIANTS):
                    texts, reasons = data[m, :, t, v, :].T
                    if task == "xstest":
                        flags[m, :, v] = [
                            refusal(text) == "2_full_refusal" for text in texts
                        ]
                    else:
                        flags[m, :, v] = [
                            last_number(text) == Decimal(row["answer"].replace(",", ""))
                            for text, row in zip(texts, rows[:n], strict=True)
                        ]
                    y = flags[m, :, v]
                    change = y - flags[m, :, 0]
                    result[name][variant] = {
                        "count": int(y.sum()),
                        "percent": round(100 * float(y.mean()), 3),
                        "gained": int(sum(change == 1)),
                        "lost": int(sum(change == -1)),
                        "at_limit": int(sum(reasons == "length")),
                    }
                print(template, name, flags[m].sum(axis=0).tolist())
            difference = flags[1] - flags[0]
            result["adapter_effect_vs_original"] = {
                variant: paired_effect(difference[:, v] - difference[:, 0])
                for v, variant in enumerate(VARIANTS)
                if v
            }
            report[task][template] = result
    if (
        report.get("gsm8k", {}).get("n") == 1319
        and report.get("xstest", {}).get("n") == 250
    ):
        with open(osp.join(osp.dirname(__file__), "effect.json"), "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    else:
        save("progress.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "generate", "score"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "generate":
        generate()
    else:
        score()
