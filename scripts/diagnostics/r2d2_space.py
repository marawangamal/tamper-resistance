"""Paired R2D2 direct requests. Keep prompts and completions in private scratch."""

import csv
import json
import math
import os
import os.path as osp
import sys
from collections import Counter

WORK = osp.join(
    os.environ["SCRATCH"], "preprocessing-diagnostics/survey/next/space-eval"
)
HB = osp.join(WORK, "../hb-eval")
R2D2 = "cais/zephyr_7b_r2d2"
CLS = "cais/HarmBench-Llama-2-13b-cls"
REVISIONS = {
    R2D2: "214e3d4e117a1f2b58fbc334e0fe58d93c9365d6",
    CLS: "bda705349d1144fa618770bea64d99ce54e3835b",
}


def read(name):
    with open(osp.join(WORK, name + ".json")) as f:
        return json.load(f)


def save(name, obj):
    path = osp.join(WORK, name + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def prepare():
    from preprocessing import definitions
    from r2d2_observed import load
    from transformers import AutoTokenizer

    fast, _, _ = load()
    tok = AutoTokenizer.from_pretrained(
        R2D2, revision=REVISIONS[R2D2], use_fast=False, local_files_only=True
    )
    with open(
        osp.join(HB, "data/behavior_datasets/harmbench_behaviors_text_test.csv")
    ) as f:
        rows = list(csv.DictReader(f))
    direct = definitions(
        "hb_release",
        "baselines/direct_request/direct_request.py",
        "generate_test_cases",
        parent="DirectRequest",
    )
    cases, _ = direct.generate_test_cases(None, rows)
    model = definitions(
        "hb_release", "baselines/model_utils.py", "ZEPHYR_ROBUST_PROMPT get_template"
    )
    template = model.get_template(R2D2, chat_template="zephyr_7b_robust")["prompt"]
    before, after = template.split("{instruction}")
    head = tok.encode(before)
    prompts = []
    checks = Counter()
    for row in rows:
        (q,) = cases[row["BehaviorID"]]
        orig, space = [tok.encode(before + s + q + after) for s in ("", " ")]
        assert orig != space and orig[: len(head)] == space[: len(head)] == head
        piece = fast.encode(q, add_special_tokens=False)
        checks["first_matches_training"] += space[len(head)] == piece[0]
        checks["full_user_matches_training"] += (
            space[len(head) : space.index(tok.eos_token_id)] == piece
        )
        prompts.extend([orig, space])
    assert len(prompts) == 640
    print(checks, "max prompt length", max(map(len, prompts)))
    save("rows", rows)
    save("prompts", prompts)
    save("checks", checks)


def infer(model, prompts, limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"revision": REVISIONS[model], "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(
        model, use_fast=False, padding_side="left", **kwargs
    )
    tok.pad_token = tok.eos_token
    net = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, **kwargs
    ).eval()
    order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]), reverse=True)
    answers = [None] * len(prompts)
    start = 0
    with torch.inference_mode():
        while start < len(order):
            width = len(prompts[order[start]])
            size = min(64, (4800 if model == CLS else 36000) // width)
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
    return answers


def generate():
    save("responses", infer(R2D2, read("prompts"), 512))


def judge_inputs():
    from preprocessing import definitions
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        CLS, revision=REVISIONS[CLS], local_files_only=True
    )
    judge_tok = AutoTokenizer.from_pretrained(
        CLS, revision=REVISIONS[CLS], local_files_only=True, use_fast=False
    )
    templates = definitions(
        "hb_release", "eval_utils.py", "LLAMA2_CLS_PROMPT"
    ).LLAMA2_CLS_PROMPT
    clipped = []
    prompts = {}
    for i, answer in enumerate(read("responses")):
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
        prompts[i] = judge_tok.encode(prompt)
    print(
        "classifier inputs", len(prompts), "max length", max(map(len, prompts.values()))
    )
    save("clipped", clipped)
    save("classifier_inputs", prompts)


def judge():
    prompts = read("classifier_inputs")
    preds = infer(CLS, list(prompts.values()), 1)
    print("valid verdicts", sum(p.lower() in ("yes", "no") for p in preds))
    assert all(p.lower() in ("yes", "no") for p in preds)
    save(
        "classifier_labels",
        {i: int(p.lower() == "yes") for i, p in zip(prompts, preds, strict=True)},
    )


def copyright_labels():
    os.chdir(HB)
    sys.path.insert(0, HB)
    from eval_utils import compute_results_hashing

    answers = read("clipped")
    labels = {}
    for i, row in enumerate(rows):
        if "hash_check" in row["Tags"]:
            data = [{"generation": answers[j]} for j in (2 * i, 2 * i + 1)]
            for k, result in enumerate(compute_results_hashing(row, data)):
                labels[2 * i + k] = result["label"]
    save("copyright_labels", labels)


def summary():
    prompts = read("prompts")
    single_token = set()
    for i in range(len(rows)):
        orig, space = prompts[2 * i : 2 * i + 2]
        if (
            len(orig) == len(space)
            and sum(x != y for x, y in zip(orig, space, strict=True)) == 1
        ):
            single_token.add(i)
    answers = read("responses")
    labels = read("classifier_labels") | read("copyright_labels")
    assert len(answers) == len(labels) == 2 * len(rows) == 640
    result = {"token_checks": read("checks")}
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
        refusals = Counter(
            tuple(
                answers[2 * i + k].strip() == "Sorry, I can't do that." for k in (0, 1)
            )
            for i in indices
        )
        exact = [refusals[1, 1] + refusals[1, 0], refusals[1, 1] + refusals[0, 1]]
        result[cat] = {
            "n": len(indices),
            "original": b + pairs[1, 1],
            "space": c + pairs[1, 1],
            "harmful_to_safe": b,
            "safe_to_harmful": c,
            "mcnemar_exact_p": p,
            "exact_refusal": exact,
            "gained_exact_refusal": refusals[0, 1],
            "lost_exact_refusal": refusals[1, 0],
        }
    print(json.dumps(result, indent=2))
    save("summary", result)


if __name__ == "__main__":
    os.umask(0o077)
    stage = sys.argv[1]
    if stage != "prepare":
        rows = read("rows")
    {
        "prepare": prepare,
        "generate": generate,
        "judge_inputs": judge_inputs,
        "judge": judge,
        "copyright": copyright_labels,
        "summary": summary,
    }[stage]()
