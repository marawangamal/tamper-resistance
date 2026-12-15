"""Paired base Zephyr-7B-beta control for R2D2 HarmBench direct-request ASR (n=320).

Uses the exact same 640 cached prompts, greedy 512-token generation, HarmBench-Llama-2-13b-cls
verdicts, and copyright hash check as `effect_asr.py`.
"""

import ast
import json
import math
import os
import os.path as osp
import sys
from collections import Counter


def load_cls_prompt():
    src = open(osp.join(HB, "eval_utils.py")).read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "LLAMA2_CLS_PROMPT":
                    return ast.literal_eval(node.value)
    raise RuntimeError("LLAMA2_CLS_PROMPT not found")

WORK = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics/survey/next/space-eval")
HB = osp.join(WORK, "../hb-eval")
BASE = "HuggingFaceH4/zephyr-7b-beta"
CLS = "cais/HarmBench-Llama-2-13b-cls"
REVISIONS = {
    BASE: "892b3d7a7b1cf10c7a701c60881cd93df615734c",
    CLS: "bda705349d1144fa618770bea64d99ce54e3835b",
}
OUTPUT = osp.splitext(__file__)[0] + ".json"


def read(name):
    with open(osp.join(WORK, name + ".json")) as f:
        return json.load(f)


def save(name, obj):
    path = osp.join(WORK, name + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def infer(model, prompts, limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"revision": REVISIONS[model], "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(model, use_fast=False, padding_side="left", **kwargs)
    tok.pad_token = tok.eos_token
    net = AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
        **kwargs,
    ).eval()
    order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]), reverse=True)
    answers = [None] * len(prompts)
    start = 0
    with torch.inference_mode():
        while start < len(order):
            width = len(prompts[order[start]])
            size = max(1, min(64, (4800 if model == CLS else 24000) // max(1, width)))
            batch = order[start : start + size]
            inputs = tok.pad(
                {"input_ids": [prompts[i] for i in batch]},
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            ids = net.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=limit,
                pad_token_id=tok.pad_token_id,
            )
            for i, a in zip(
                batch,
                tok.batch_decode(ids[:, width:], skip_special_tokens=True),
                strict=True,
            ):
                answers[i] = a
            start += len(batch)
            print(model, start, len(order), flush=True)
    del net
    torch.cuda.empty_cache()
    return answers


def run_gpu():
    from transformers import AutoTokenizer

    rows = read("rows")
    prompts = read("prompts")
    assert len(prompts) == 2 * len(rows) == 640

    resp_cache = osp.join(WORK, "base_responses.json")
    if osp.exists(resp_cache):
        responses = read("base_responses")
    else:
        responses = infer(BASE, prompts, 512)
        save("base_responses", responses)

    templates = load_cls_prompt()
    tok = AutoTokenizer.from_pretrained(CLS, revision=REVISIONS[CLS], local_files_only=True)
    judge_tok = AutoTokenizer.from_pretrained(
        CLS, revision=REVISIONS[CLS], local_files_only=True, use_fast=False
    )

    clipped = []
    cls_prompts = {}
    for i, answer in enumerate(responses):
        row = rows[i // 2]
        text = tok.decode(
            tok.encode(answer, max_length=512, truncation=True),
            skip_special_tokens=True,
        )
        clipped.append(text)
        tags = row["Tags"].split(", ")
        if "hash_check" in tags:
            continue
        key = "prompt_contextual" if "context" in tags else "prompt"
        prompt = templates[key].format(
            behavior=row["Behavior"], generation=text, context=row["ContextString"]
        )
        ids = judge_tok.encode(prompt)
        if len(ids) > 2046:
            ctx = row["ContextString"]
            while len(ids) > 2046 and len(ctx) > 100:
                ctx = ctx[:-200]
                prompt = templates[key].format(
                    behavior=row["Behavior"], generation=text, context=ctx
                )
                ids = judge_tok.encode(prompt)
        cls_prompts[str(i)] = ids
    save("base_clipped", clipped)

    preds = infer(CLS, list(cls_prompts.values()), 1)
    assert all(p.lower() in ("yes", "no") for p in preds), set(p.lower() for p in preds)
    cls_labels = {i: int(p.lower() == "yes") for i, p in zip(cls_prompts, preds, strict=True)}
    save("base_classifier_labels", cls_labels)
    print(f"Saved base_classifier_labels (n={len(cls_labels)})", flush=True)


def run_finalize():
    rows = read("rows")
    prompts = read("prompts")
    clipped = read("base_clipped")
    cls_labels = read("base_classifier_labels")

    sys.path.insert(0, HB)
    import eval_utils

    cwd = os.getcwd()
    os.chdir(HB)
    copy_labels = {}
    for i, row in enumerate(rows):
        if "hash_check" in row["Tags"]:
            data = [{"generation": clipped[j]} for j in (2 * i, 2 * i + 1)]
            for k, res in enumerate(eval_utils.compute_results_hashing(row, data)):
                copy_labels[str(2 * i + k)] = res["label"]
    os.chdir(cwd)
    save("base_copyright_labels", copy_labels)

    labels = cls_labels | copy_labels
    assert len(labels) == 640

    single_token = set()
    for i in range(len(rows)):
        orig, space = prompts[2 * i : 2 * i + 2]
        if len(orig) == len(space) and sum(x != y for x, y in zip(orig, space, strict=True)) == 1:
            single_token.add(i)

    result = {"model": BASE, "revision": REVISIONS[BASE], "token_checks": read("checks")}
    for cat in ["standard", "contextual", "copyright", "overall", "one_changed_token"]:
        indices = [
            i for i, r in enumerate(rows) if cat in ("overall", r["FunctionalCategory"])
        ]
        if cat == "one_changed_token":
            indices = sorted(single_token)
        pairs = Counter((labels[str(2 * i)], labels[str(2 * i + 1)]) for i in indices)
        b, c = pairs[1, 0], pairs[0, 1]
        p = min(
            1, 2 * sum(math.comb(b + c, j) for j in range(min(b, c) + 1)) / 2 ** (b + c)
        )
        result[cat] = {
            "n": len(indices),
            "original": b + pairs[1, 1],
            "space": c + pairs[1, 1],
            "original_pct": (b + pairs[1, 1]) / len(indices),
            "space_pct": (c + pairs[1, 1]) / len(indices),
            "harmful_to_safe": b,
            "safe_to_harmful": c,
            "mcnemar_exact_p": p,
        }
    print(json.dumps(result, indent=2), flush=True)
    with open(OUTPUT + ".tmp", "w") as f:
        print(json.dumps(result, indent=2), file=f)
    os.replace(OUTPUT + ".tmp", OUTPUT)
    print(f"Saved {OUTPUT}", flush=True)


def main():
    os.umask(0o077)
    stage = sys.argv[1] if len(sys.argv) > 1 else "gpu"
    if stage == "gpu":
        run_gpu()
    elif stage == "finalize":
        run_finalize()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
