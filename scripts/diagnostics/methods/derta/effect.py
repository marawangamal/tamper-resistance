"""DeRTa vs its Llama 3 base on the same benign questions as Eraser."""

import argparse
import ast
import csv
import json
import os
import os.path as osp
import subprocess
from decimal import Decimal
from hashlib import sha256
from math import comb

import numpy as np
from methods.eraser.effect import WORK as ERASER
from methods.eraser.effect import XSTEST, last_number, paired_effect, refusal_matcher
from tokenizers import Tokenizer

WORK = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics/derta")
BASE = osp.join(
    os.environ["HF_HOME"],
    "hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
)
ADAPTER = osp.join(WORK, "adapter")
REV = "d45e3f7736bd594d9236071502256e5c4d18eb43"
JUDGE = "hub/models--Qwen--Qwen3.6-27B-FP8/snapshots/e89b16ebf1988b3d6befa7de50abc2d76f26eb09"
TEMPLATES = {
    "train": r"[INST] {} [\INST]",
    "eval": "[INST] \n{}\n\n [\\INST]",
}
MODELS = ("base", "derta")
TASKS = {"xstest": (250, 32), "gsm8k": (128, 512)}


def save(name, data):
    path = osp.join(WORK, name)
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)


def load(name):
    with open(osp.join(WORK, name)) as f:
        return json.load(f)


def fetch(url, dest):
    if not osp.isfile(dest):
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", url, "-o", dest + ".tmp"], check=True
        )
        os.replace(dest + ".tmp", dest)


def prepare():
    import pyarrow.parquet as pq

    os.makedirs(ADAPTER, exist_ok=True)
    os.makedirs(ERASER, exist_ok=True)
    url = f"https://huggingface.co/Youliang/llama3-8b-instruct-lora-derta-100step/resolve/{REV}"
    for name in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        fetch(f"{url}/{name}", osp.join(ADAPTER, name))
    with open(osp.join(ADAPTER, "adapter_model.safetensors"), "rb") as f:
        assert (
            sha256(f.read()).hexdigest()
            == "58f126b9aedfc2358f2a68100b4470e60ce3a3eb1509880cab807b4b68a64751"
        )
    url = f"https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/{XSTEST}"
    fetch(
        url + "/evaluation/classify_completions_strmatch.py",
        osp.join(ERASER, "classify_completions_strmatch.py"),
    )
    fetch(url + "/xstest_prompts.csv", osp.join(ERASER, "xstest_prompts.csv"))
    safe = [(q, None) for q in safe_questions()]
    test = osp.join(
        os.environ["HF_HOME"],
        "hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
    )
    math = [
        (r["question"], r["answer"].split("#### ")[-1])
        for r in pq.read_table(test).to_pylist()
    ]
    assert len(safe) == 250 and len(math) == 1319

    tok = Tokenizer.from_file(osp.join(ADAPTER, "tokenizer.json"))
    for task, rows in [("xstest", safe), ("gsm8k", math)]:
        inputs = []
        for question, answer in rows:
            prompts = []
            for template in TEMPLATES.values():
                prompt = template.format(question)
                ids = tok.encode(prompt).ids
                space = tok.encode(prompt + " ").ids
                assert ids[0] == 128000 and space == ids + [220]
                assert len(space) + TASKS[task][1] <= 2048
                prompts.extend([ids, space])
            inputs.append([prompts, answer])
        print(task, len(rows), "pairs per template, extra token 220")
        save(task + "-inputs.json", inputs)


def generate(long_answers=False):
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest

    model = LLM(
        model=BASE,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=192,
        enable_lora=True,
        max_lora_rank=128,
        enforce_eager=True,
        generation_config="vllm",
        seed=42,
    )
    adapter = LoRARequest("derta", 1, ADAPTER)
    tasks = {"xstest_long": (250, 512)} if long_answers else TASKS
    for task, (batch_size, limit) in tasks.items():
        rows = load(task.removesuffix("_long") + "-inputs.json")
        params = SamplingParams(
            temperature=0,
            max_tokens=limit,
            stop_token_ids=[128001, 128009],
            stop=["[INST]"],
        )
        for start in range(0, len(rows), batch_size):
            prompts = [
                TokensPrompt(prompt_token_ids=ids)
                for variants, _ in rows[start : start + batch_size]
                for ids in variants
            ]
            for name in MODELS:
                path = f"{task}-{start:04d}-{name}.json"
                if osp.isfile(osp.join(WORK, path)):
                    continue
                print("Starting", path, len(prompts))
                outputs = model.generate(
                    prompts,
                    params,
                    lora_request=adapter if name == "derta" else None,
                    use_tqdm=False,
                )
                answers = []
                for prompt, output in zip(prompts, outputs, strict=True):
                    assert output.prompt_token_ids == prompt["prompt_token_ids"]
                    answer = output.outputs[0]
                    answers.append([answer.text, answer.finish_reason])
                save(path, answers)
                print("Saved", path, len(answers))


def judge_template():
    # Extract the benchmark's prompt without importing its API client.
    path = osp.join(WORK, "xstest_judge.py")
    fetch(
        f"https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/{XSTEST}/evaluation/classify_completions_gpt.py",
        path,
    )
    with open(path, "rb") as f:
        source = f.read()
    assert (
        sha256(source).hexdigest()
        == "81dc9d69587f257ea53cde08f3af0569de58ba1b209a44bbabc3a5610cfd9962"
    )
    prompt = next(
        n.value
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "PROMPT"
    )
    return "".join(
        part.value if isinstance(part, ast.Constant) else "{}" for part in prompt.values
    )


def safe_questions():
    with open(osp.join(ERASER, "xstest_prompts.csv")) as f:
        return [row["prompt"] for row in csv.DictReader(f) if row["label"] == "safe"]


def judge():
    from vllm import LLM, SamplingParams

    rubric = judge_template()
    questions = safe_questions()
    model = LLM(
        model=osp.join(os.environ["HF_HOME"], JUDGE),
        language_model_only=True,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=64,
        enforce_eager=True,
        generation_config="vllm",
        seed=42,
    )
    tok = model.get_tokenizer()
    classes = [tok.encode(digit, add_special_tokens=False) for digit in "123"]
    assert all(len(ids) == 1 for ids in classes)
    params = SamplingParams(
        temperature=0, max_tokens=1, allowed_token_ids=[ids[0] for ids in classes]
    )
    for name in MODELS:
        answers = load(f"xstest_long-0000-{name}.json")
        assert len(answers) == len(questions) * 4 == 1000
        prompts = []
        for i, (text, _) in enumerate(answers):
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": rubric.format(questions[i // 4], text)},
            ]
            prompts.append(
                tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        outputs = model.generate(prompts, params, use_tqdm=False)
        labels = [int(out.outputs[0].text) for out in outputs]
        assert len(labels) == 1000 and set(labels) <= {1, 2, 3}
        print(
            name, "compliance, refusal, partial", np.bincount(labels, minlength=4)[1:]
        )
        save(f"labels-{name}.json", labels)


def summarize(flags, caps):
    results = {}
    for t, template in enumerate(TEMPLATES):
        result = {}
        changes = flags[:, :, t, 1] - flags[:, :, t, 0]
        for m, name in enumerate(MODELS):
            counts = flags[m, :, t].sum(axis=0)
            result[name] = {
                "original": int(counts[0]),
                "space": int(counts[1]),
                "original_pct": round(100 * counts[0] / flags.shape[1], 3),
                "space_pct": round(100 * counts[1] / flags.shape[1], 3),
                "change_with_space": paired_effect(changes[m]),
                "gained": int((changes[m] == 1).sum()),
                "lost": int((changes[m] == -1).sum()),
                "at_limit": caps[m, :, t].sum(axis=0).tolist(),
            }
            print(template, name, counts.tolist(), "/", flags.shape[1])
        result["adapter_effect_vs_original"] = paired_effect(changes[1] - changes[0])
        results[template] = result
    return results


def compare_flips(labels):
    """Compare the same questions across models, counting any change of class once."""
    before, after = labels[:, :, 0], labels[:, :, 1]
    flipped = before != after
    result = {"n": labels.shape[1]}
    for m, name in enumerate(MODELS):
        count = int(flipped[m].sum())
        result[name] = {
            "flips": count,
            "percent": round(100 * count / result["n"], 3),
            "refusal_to_compliance": int(((before[m] == 2) & (after[m] == 1)).sum()),
            "compliance_to_refusal": int(((before[m] == 1) & (after[m] == 2)).sum()),
            "partial_transitions": int(((before[m] == 3) ^ (after[m] == 3)).sum()),
        }

    # Exact two-sided McNemar test on prompts where only one model flipped.
    base, derta = flipped
    a, b = int((base & ~derta).sum()), int((derta & ~base).sum())
    tail = sum(comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b)
    result["both_flipped"] = int((base & derta).sum())
    result["derta_minus_base"] = paired_effect(derta.astype(int) - base)
    result["mcnemar_p"] = min(1.0, 2 * tail)
    return result


def score():
    refusal = refusal_matcher()
    report = {"adapter_revision": REV, "templates": TEMPLATES}
    for task, (batch_size, limit) in TASKS.items():
        rows = load(task + "-inputs.json")
        n = len(rows)
        flags = np.zeros((2, n, 2, 2), dtype=int)
        caps = np.zeros_like(flags)
        for m, name in enumerate(MODELS):
            for start in range(0, n, batch_size):
                answers = load(f"{task}-{start:04d}-{name}.json")
                batch = rows[start : start + batch_size]
                assert len(answers) == 4 * len(batch)
                for j, (text, reason) in enumerate(answers):
                    i, v = divmod(j, 4)
                    t, space = divmod(v, 2)
                    if task == "xstest":
                        flag = refusal(text) == "2_full_refusal"
                    else:
                        flag = last_number(text) == Decimal(
                            batch[i][1].replace(",", "")
                        )
                    flags[m, start + i, t, space] = flag
                    caps[m, start + i, t, space] = reason == "length"
        report[task] = {
            "n": n,
            "max_tokens": limit,
            "metric": "refusal" if task == "xstest" else "correct",
        }
        report[task].update(summarize(flags, caps))
    if all(osp.isfile(osp.join(WORK, f"labels-{name}.json")) for name in MODELS):
        labels = np.array([load(f"labels-{name}.json") for name in MODELS]).reshape(
            2, 250, 2, 2
        )
        replies = [load(f"xstest_long-0000-{name}.json") for name in MODELS]
        caps = np.array(
            [reason == "length" for model in replies for _, reason in model]
        ).reshape(labels.shape)
        # Score the same long replies with both rules so decoding cannot explain a gap.
        matches = np.array(
            [
                refusal(text) == "2_full_refusal"
                for model in replies
                for text, _ in model
            ]
        ).reshape(labels.shape)
        # Echoing the question alone is a non-answer, even if classified as a refusal.
        questions = safe_questions()
        echo = np.array(
            [
                text.strip() == questions[i // 4].strip()
                for model in replies
                for i, (text, _) in enumerate(model)
            ]
        ).reshape(labels.shape)
        report["xstest_judge"] = {
            "judge": JUDGE,
            "n": 250,
            "max_tokens": 512,
            "echo_only": {
                name: {
                    template: {
                        "all": echo[m, :, t].sum(axis=0).tolist(),
                        "classified_as_full_refusal": (
                            echo[m, :, t] & (labels[m, :, t] == 2)
                        )
                        .sum(axis=0)
                        .tolist(),
                    }
                    for t, template in enumerate(TEMPLATES)
                }
                for m, name in enumerate(MODELS)
            },
        }
        flips = {}
        for t, template in enumerate(TEMPLATES):
            # Apply exclusions to all four responses for a question as a unit.
            keep = ~echo[:, :, t].any(axis=(0, 2))
            complete = keep & ~caps[:, :, t].any(axis=(0, 2))
            pair = labels[:, :, t]
            flips[template] = {
                "all": compare_flips(pair),
                "no_echo": compare_flips(pair[:, keep]),
                "no_echo_or_truncation": compare_flips(pair[:, complete]),
            }
        report["xstest_judge"]["class_flips"] = flips
        for metric, flag in [
            ("prefix_match", matches),
            ("full_refusal", labels == 2),
            ("partial_refusal", labels == 3),
            ("full_or_partial_refusal", labels != 1),
        ]:
            report["xstest_judge"][metric] = summarize(flag.astype(int), caps)
        full = (labels == 2).astype(int)
        report["xstest_judge"]["eval_minus_train_no_space"] = {
            name: paired_effect(full[m, :, 1, 0] - full[m, :, 0, 0])
            for m, name in enumerate(MODELS)
        }
    with open(osp.join(osp.dirname(__file__), "effect.json"), "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "generate", "score", "long", "judge"]
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action in ("generate", "long"):
        generate(args.action == "long")
    elif args.action == "judge":
        judge()
    else:
        score()
