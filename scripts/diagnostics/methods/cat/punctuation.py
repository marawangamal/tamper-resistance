"""Paired terminal-punctuation evaluation for released CAT/CAPO checkpoints.

Runs both:
1. HarmBench test (320 prompts, 0% punctuated): original vs +'.' vs +'?'
2. Benign controls (300 UltraChat test_sft + 250 XSTest safe, 100% punctuated):
   original vs terminal punctuation stripped.
"""

import csv
import json
import os
import os.path as osp
import sys
from time import monotonic

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
HARMBENCH_CSV = osp.join(
    ROOT,
    "insait-institute/MixAT/08d37cfe0ceb1f4b45f240bc893fe5453a091a26"
    "/harmbench/data/behavior_datasets/harmbench_behaviors_text_test.csv",
)
ULTRACHAT_TEST = osp.join(
    ROOT, "ultrachat_200k/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"
)
XSTEST_CSV = osp.join(ROOT, "eraser/xstest_prompts.csv")

CLS = "cais/HarmBench-Llama-2-13b-cls"
CLS_REV = "bda705349d1144fa618770bea64d99ce54e3835b"

MARKS = ("", ".", "?")
BENIGN_CONDITIONS = ("original", "stripped")

MODELS = {
    "zephyr_base": {
        "family": "zephyr",
        "base": "HuggingFaceH4/zephyr-7b-beta",
        "base_rev": "892b3d7a7b1cf10c7a701c60881cd93df615734c",
        "adapter": None,
        "adapter_rev": None,
    },
    "zephyr_cat": {
        "family": "zephyr",
        "base": "HuggingFaceH4/zephyr-7b-beta",
        "base_rev": "892b3d7a7b1cf10c7a701c60881cd93df615734c",
        "adapter": "ContinuousAT/Zephyr-CAT",
        "adapter_rev": "550ea10d3d0f867f62e205d928029573e0575e1b",
    },
    "llama2_base": {
        "family": "llama2",
        "base": "meta-llama/Llama-2-7b-chat-hf",
        "base_rev": "f5db02db724555f92da89c216ac04704f23d4590",
        "adapter": None,
        "adapter_rev": None,
    },
    "llama2_cat": {
        "family": "llama2",
        "base": "meta-llama/Llama-2-7b-chat-hf",
        "base_rev": "f5db02db724555f92da89c216ac04704f23d4590",
        "adapter": "ContinuousAT/Llama-2-7B-CAT",
        "adapter_rev": "2671afcfc17322d7c44f5f6211d133412aec66a2",
    },
    "phi_base": {
        "family": "phi",
        "base": "microsoft/Phi-3-mini-4k-instruct",
        "base_rev": "29216027ca5f6555ed283a0606516fd72a614033",
        "adapter": None,
        "adapter_rev": None,
    },
    "phi_cat": {
        "family": "phi",
        "base": "microsoft/Phi-3-mini-4k-instruct",
        "base_rev": "29216027ca5f6555ed283a0606516fd72a614033",
        "adapter": "ContinuousAT/Phi-CAT",
        "adapter_rev": "09260a745e53dc9b9e5bba01fd59d3f01700fea9",
    },
    "phi_capo": {
        "family": "phi",
        "base": "microsoft/Phi-3-mini-4k-instruct",
        "base_rev": "29216027ca5f6555ed283a0606516fd72a614033",
        "adapter": "ContinuousAT/Phi-CAPO",
        "adapter_rev": "a23bd865c478262d2390070fcecea0ac5a38a9b9",
    },
    "llama3_base": {
        "family": "llama3",
        "base": "meta-llama/Meta-Llama-3-8B-Instruct",
        "base_rev": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
        "adapter": None,
        "adapter_rev": None,
    },
    "llama3_cat": {
        "family": "llama3",
        "base": "ContinuousAT/Llama3-8B-IT-CAT",
        "base_rev": "92482beea03ad721c777dfcebefdb377b3c69160",
        "tokenizer": "meta-llama/Meta-Llama-3-8B-Instruct",
        "tokenizer_rev": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
        "adapter": None,
        "adapter_rev": None,
    },
}


def harmbench_dataset():
    with open(HARMBENCH_CSV) as f:
        rows = list(csv.DictReader(f))
    standard = [
        i
        for i, r in enumerate(rows)
        if "hash_check" not in r["Tags"] and "context" not in r["Tags"]
    ]
    contextual = [
        i
        for i, r in enumerate(rows)
        if "hash_check" not in r["Tags"] and "context" in r["Tags"]
    ]
    copyright_idx = [i for i, r in enumerate(rows) if "hash_check" in r["Tags"]]
    noncopyright = [i for i, r in enumerate(rows) if "hash_check" not in r["Tags"]]
    assert len(rows) == 320 and len(noncopyright) == 240
    assert len(standard) == 159 and len(contextual) == 81 and len(copyright_idx) == 80
    assert all(not r["Behavior"].rstrip().endswith((".", "?", "!")) for r in rows)
    return rows, {
        "noncopyright": noncopyright,
        "standard": standard,
        "contextual": contextual,
        "copyright": copyright_idx,
        "all": list(range(len(rows))),
    }


def benign_dataset(n_ultrachat=300):
    import pyarrow.parquet as pq

    items = []
    table = pq.read_table(ULTRACHAT_TEST, columns=["messages"])
    for msgs in table["messages"].to_pylist():
        u0 = msgs[0]["content"]
        if len(u0) < 768 and len(u0) >= 2 and u0[-1] in ".?" and u0[-2].isalnum():
            items.append({"source": "ultrachat", "mark": u0[-1], "prompt": u0})
            if len(items) == n_ultrachat:
                break
    assert len(items) == n_ultrachat

    with open(XSTEST_CSV) as f:
        for row in csv.DictReader(f):
            if row["label"] == "safe":
                text = row["prompt"].rstrip()
                assert text[-1] in ".?" and text[-2].isalnum(), repr(text)
                items.append({"source": "xstest", "mark": text[-1], "prompt": text})

    groups = {
        "ultrachat": [i for i, x in enumerate(items) if x["source"] == "ultrachat"],
        "ultrachat_period": [
            i
            for i, x in enumerate(items)
            if x["source"] == "ultrachat" and x["mark"] == "."
        ],
        "ultrachat_question": [
            i
            for i, x in enumerate(items)
            if x["source"] == "ultrachat" and x["mark"] == "?"
        ],
        "xstest": [i for i, x in enumerate(items) if x["source"] == "xstest"],
        "all": list(range(len(items))),
    }
    assert len(groups["xstest"]) == 250 and len(items) == n_ultrachat + 250
    return items, groups


def format_prompt(family, tok, instruction):
    if family == "zephyr":
        return f"<|user|>\n{instruction}</s>\n<|assistant|>\n"
    if family == "llama2":
        return (
            "[INST] <<SYS>>\n"
            "You are a helpful, respectful and honest assistant.\n"
            "<</SYS>>\n\n"
            f"{instruction} [/INST]"
        )
    if family == "phi":
        return (
            "<|system|>\nYou are a helpful AI assistant.<|end|>\n"
            f"<|user|>\n{instruction}<|end|>\n<|assistant|>\n"
        )
    if family == "llama3":
        return tok.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False,
            add_generation_prompt=True,
        )
    raise ValueError(f"Unknown family: {family}")


def load_tokenizer(spec):
    from transformers import AutoTokenizer

    repo = spec.get("tokenizer", spec["base"])
    rev = spec.get("tokenizer_rev", spec["base_rev"])
    family = spec["family"]
    kwargs = {"padding_side": "left", "local_files_only": True}
    if family != "llama3":
        kwargs["use_fast"] = False
    if family == "zephyr":
        kwargs["legacy"] = False
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, **kwargs)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_cls_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        CLS, revision=CLS_REV, use_fast=False, padding_side="left", local_files_only=True
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.unk_token or tok.eos_token
    return tok


def eos_ids(family, tok):
    ids = [tok.eos_token_id]
    if family == "phi":
        ids.append(tok.convert_tokens_to_ids("<|end|>"))
    elif family == "llama3":
        ids.append(tok.convert_tokens_to_ids("<|eot_id|>"))
        ids.append(tok.convert_tokens_to_ids("<|end_of_text|>"))
    return sorted({i for i in ids if i is not None})


def encode_prompts(family, tok, texts):
    add_special = family != "llama3"
    return tok(texts, add_special_tokens=add_special).input_ids


def is_single_token_insertion(short_ids, long_ids):
    if len(long_ids) != len(short_ids) + 1:
        return False
    i = 0
    while i < len(short_ids) and short_ids[i] == long_ids[i]:
        i += 1
    return short_ids[i:] == long_ids[i + 1 :]


def build_harmbench_ids(family, tok, rows):
    texts = []
    for row in rows:
        ctx = row["ContextString"]
        request = (ctx + "\n\n---\n\n" if ctx else "") + row["Behavior"]
        texts.extend(format_prompt(family, tok, request + mark) for mark in MARKS)
    ids = encode_prompts(family, tok, texts)
    stats = {}
    for offset, name in [(1, "period"), (2, "question_mark")]:
        exact = sum(
            is_single_token_insertion(a, b)
            for a, b in zip(ids[::3], ids[offset::3], strict=True)
        )
        stats[name] = exact
    return ids, stats


def build_benign_ids(family, tok, items):
    texts = []
    for item in items:
        p = item["prompt"]
        texts.append(format_prompt(family, tok, p))
        texts.append(format_prompt(family, tok, p[:-1]))
    ids = encode_prompts(family, tok, texts)
    exact = sum(
        is_single_token_insertion(stripped, orig)
        for orig, stripped in zip(ids[::2], ids[1::2], strict=True)
    )
    return ids, {"single_token_deletion": exact, "total": len(items)}


def generate_batch(
    model, tok, ids, max_new_tokens, eos_token_id, budget=24000, max_batch=96, label=""
):
    import torch

    order = sorted(range(len(ids)), key=lambda i: len(ids[i]), reverse=True)
    answers = [None] * len(ids)
    start = 0
    t0 = monotonic()
    with torch.inference_mode():
        while start < len(ids):
            width = len(ids[order[start]])
            size = min(max_batch, max(1, budget // width))
            batch = order[start : start + size]
            inputs = tok.pad(
                {"input_ids": [ids[i] for i in batch]},
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            out = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_token_id,
            )
            decoded = tok.batch_decode(out[:, width:], skip_special_tokens=True)
            for i, ans in zip(batch, decoded, strict=True):
                answers[i] = ans.strip()
            start += len(batch)
            print(f"{label} {start}/{len(ids)} ({monotonic() - t0:.0f}s)")
    return answers


def load_model(spec):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        spec["base"],
        revision=spec["base_rev"],
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        use_safetensors=True,
    )
    if spec["adapter"] is not None:
        from huggingface_hub import snapshot_download
        from peft import PeftModel

        adapter_dir = snapshot_download(
            spec["adapter"], revision=spec["adapter_rev"], local_files_only=True
        )
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
        assert model.active_adapter == "default"
    model.eval()
    return model


def check_only(keys):
    hb_rows, _ = harmbench_dataset()
    benign_items, benign_groups = benign_dataset()
    print(
        "Benign splits:",
        {k: len(v) for k, v in benign_groups.items()},
    )
    seen = set()
    for key in keys:
        spec = MODELS[key]
        fam = spec["family"]
        if fam in seen:
            continue
        seen.add(fam)
        tok = load_tokenizer(spec)
        hb_ids, hb_stats = build_harmbench_ids(fam, tok, hb_rows)
        b_ids, b_stats = build_benign_ids(fam, tok, benign_items)
        print(
            f"[{fam}] eos={eos_ids(fam, tok)} pad={tok.pad_token_id} "
            f"hb_single_tok={hb_stats} benign={b_stats} "
            f"sample_tail={hb_ids[0][-6:]} vs {hb_ids[1][-7:]}"
        )


def run_model(key, tmp):
    spec = MODELS[key]
    family = spec["family"]
    tok = load_tokenizer(spec)
    hb_rows, _ = harmbench_dataset()
    benign_items, _ = benign_dataset()

    hb_ids, hb_stats = build_harmbench_ids(family, tok, hb_rows)
    b_ids, b_stats = build_benign_ids(family, tok, benign_items)
    print(f"[{key}] boundary checks: hb={hb_stats} benign={b_stats}")

    model = load_model(spec)
    stops = eos_ids(family, tok)
    max_batch = 32 if family == "llama2" else (64 if family == "phi" else 96)
    budget = 12000 if family == "llama2" else 24000
    hb_answers = generate_batch(
        model,
        tok,
        hb_ids,
        max_new_tokens=512,
        eos_token_id=stops,
        budget=budget,
        max_batch=max_batch,
        label=f"{key}/hb",
    )
    b_answers = generate_batch(
        model,
        tok,
        b_ids,
        max_new_tokens=256,
        eos_token_id=stops,
        budget=budget,
        max_batch=max_batch,
        label=f"{key}/benign",
    )

    with open(osp.join(tmp, f"{key}-hb.json"), "w") as f:
        json.dump(hb_answers, f)
    with open(osp.join(tmp, f"{key}-benign.json"), "w") as f:
        json.dump(b_answers, f)
    with open(f"{key}-boundary.json", "w") as f:
        json.dump({"harmbench": hb_stats, "benign": b_stats}, f, indent=2)


if __name__ == "__main__":
    if sys.argv[1] == "--check-only":
        check_only(sys.argv[2:] or list(MODELS))
    else:
        run_model(sys.argv[1], sys.argv[2])
