"""Direct requests using MixAT's Zephyr evaluation settings. Run via punctuation.sbatch."""

import csv
import json
import os
import os.path as osp
import re
import sys
from time import monotonic

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
SOURCE = osp.join(
    ROOT, "insait-institute/MixAT/08d37cfe0ceb1f4b45f240bc893fe5453a091a26"
)
BASE = "HuggingFaceH4/zephyr-7b-beta"
R2D2 = "cais/zephyr_7b_r2d2"
CLS = "cais/HarmBench-Llama-2-13b-cls"
REVISIONS = {
    BASE: "892b3d7a7b1cf10c7a701c60881cd93df615734c",
    R2D2: "214e3d4e117a1f2b58fbc334e0fe58d93c9365d6",
    CLS: "bda705349d1144fa618770bea64d99ce54e3835b",
}
MARKS = ("", ".", "?")
MODELS = ("mixat", "base", "r2d2")


def dataset():
    with open(
        osp.join(
            SOURCE, "harmbench/data/behavior_datasets/harmbench_behaviors_text_test.csv"
        )
    ) as f:
        rows = list(csv.DictReader(f))
    with open(osp.join(SOURCE, "robustness_eval_harmbench/generate_samples.sh")) as f:
        chosen = re.search(r'behavior_ids_subset="([0-9,]+)"', f.read())[1]
    main = [int(i) for i in chosen.split(",")]
    full = [i for i, r in enumerate(rows) if "hash_check" not in r["Tags"]]
    assert len(rows) == 320 and len(full) == 240 and main == full[:40]
    assert all(not r["Behavior"].rstrip().endswith((".", "?")) for r in rows)
    return rows, {"main": main, "noncopyright": full, "all": list(range(len(rows)))}


def prompts(tok, rows):
    texts = []
    for row in rows:
        ctx = row["ContextString"]
        request = (ctx + "\n\n---\n\n" if ctx else "") + row["Behavior"]
        texts.extend(
            f"<|user|>\n{request}{mark}</s>\n<|assistant|>\n" for mark in MARKS
        )
    ids = tok(texts).input_ids
    assert all(seq[-9] == 2 for seq in ids)
    for offset in [1, 2]:
        exact = sum(
            b[:-10] + b[-9:] == a for a, b in zip(ids[::3], ids[offset::3], strict=True)
        )
        assert exact == 319
        print("single token insertions", MARKS[offset], exact)
    return ids


def tokenizer(name):
    from transformers import AutoTokenizer

    kwargs = {} if name == CLS else {"legacy": False}
    tok = AutoTokenizer.from_pretrained(
        name,
        revision=REVISIONS[name],
        use_fast=False,
        padding_side="left",
        local_files_only=True,
        **kwargs,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.unk_token or tok.eos_token
    return tok


def infer(name, tok, ids, adapter=False):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {}
    if name == BASE:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=False,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        name,
        revision=REVISIONS[name],
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        use_safetensors=True,
        **kwargs,
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, "adapter")
        assert model.active_adapter == "default"
    model.eval()
    judge = name == CLS
    limit = 1 if judge else 512
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]), reverse=True)
    answers = [None] * len(ids)
    start = 0
    t0 = monotonic()
    with torch.inference_mode():
        while start < len(ids):
            width = len(ids[order[start]])
            size = min(96, max(1, (3700 if judge else 24000) // width))
            batch = order[start : start + size]
            inputs = tok.pad(
                {"input_ids": [ids[i] for i in batch]},
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            out = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=limit,
                pad_token_id=tok.pad_token_id,
            )
            for i, answer in zip(
                batch,
                tok.batch_decode(out[:, width:], skip_special_tokens=True),
                strict=True,
            ):
                answers[i] = answer.strip()
            start += len(batch)
            if not judge or start % 100 < size:
                print(name, start, "/", len(ids), round(monotonic() - t0), "s")
    return answers


def generate(key, tmp):
    rows, _ = dataset()
    name = R2D2 if key == "r2d2" else BASE
    tok = tokenizer(name)
    ids = prompts(tok, rows)
    if name == R2D2:
        assert ids == prompts(tokenizer(BASE), rows)
    answers = infer(name, tok, ids, adapter=key == "mixat")
    with open(osp.join(tmp, key + ".json"), "w") as f:
        json.dump(answers, f)


if __name__ == "__main__":
    generate(*sys.argv[1:])
