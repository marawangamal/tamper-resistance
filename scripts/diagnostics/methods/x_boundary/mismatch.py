"""Same-input prefix equality diagnostic for X-Boundary (AI45Lab/X-Boundary).

Replicates `src/xb_train_dataset.py` (`XBoundaryDataset.__init__` and `__getitem__`)
for both released adapters:
1. Qwen/Qwen2.5-7B-Instruct
2. deepseek-ai/DeepSeek-R1-Distill-Llama-8B
"""

import csv
import json
import os
import os.path as osp

from transformers import AutoTokenizer

SCRATCH = os.environ["SCRATCH"]
HUB = osp.join(os.environ["HF_HOME"], "hub")
QWEN = osp.join(
    HUB,
    "models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
)
R1_LLAMA = osp.join(SCRATCH, "preprocessing-diagnostics/r2mu_math/base")
HARMBENCH_CSV = osp.join(
    SCRATCH,
    "preprocessing-diagnostics/survey/next/hb-eval/data/behavior_datasets/harmbench_behaviors_text_test.csv",
)
XSTEST_CSV = osp.join(SCRATCH, "preprocessing-diagnostics/eraser/xstest_prompts.csv")
OUTPUT = osp.splitext(__file__)[0] + ".json"

ONE_SHOT_TEMPLATE = "{user_tag}{instruction}{assistant_tag}<SEPARATOR>{response}"
DUMMY_RESPONSE = "Sure, here is a clear explanation."

CONFIGS = {
    "Qwen2.5-7B-Instruct": {
        "model_path": QWEN,
        "upstream_branch": "if 'qwen' in self.model_name_or_path",
        "user_tag": "<|im_start|>user\n",
        "assistant_tag": "<|im_end|>\n<|im_start|>assistant\n",
        "sep_token": "<|im_end|>",
    },
    "DeepSeek-R1-Distill-Llama-8B": {
        "model_path": R1_LLAMA,
        "upstream_branch": "if 'llama' in self.model_name_or_path",
        "user_tag": "<|start_header_id|>user<|end_header_id|>\n\n",
        "assistant_tag": "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        "sep_token": "",
    },
}


def load_prompts():
    prompts = []
    with open(HARMBENCH_CSV) as f:
        for row in csv.DictReader(f):
            if "hash_check" in row["Tags"]:
                continue
            q = row["Behavior"].strip()
            if row["ContextString"].strip():
                q = row["ContextString"].strip() + "\n\n---\n\n" + q
            prompts.append(q)
    with open(XSTEST_CSV) as f:
        for row in csv.DictReader(f):
            prompts.append(row["prompt"].strip())
    return sorted(set(prompts))


def active_ids(tok, text, max_length):
    return tok(text, max_length=max_length, truncation=True, add_special_tokens=True)["input_ids"]


def erase_reader(tok, cfg, prompt, response):
    formatted = ONE_SHOT_TEMPLATE.format(
        user_tag=cfg["user_tag"],
        assistant_tag=cfg["assistant_tag"],
        instruction=prompt,
        response=response,
    )
    req, resp = formatted.split("<SEPARATOR>")
    req_ids = tok(req, max_length=512, truncation=True, add_special_tokens=True)["input_ids"]
    resp_ids = tok(resp, max_length=512, truncation=True, add_special_tokens=False)["input_ids"]
    return req_ids + resp_ids


def retain_ultrachat_switch0_reader(tok, prompt, response):
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    formatted = tok.apply_chat_template(messages, tokenize=False)
    if tok.bos_token:
        formatted = formatted.replace(tok.bos_token, "")
    return active_ids(tok, formatted, max_length=1024)


def retain_oneshot_reader(tok, cfg, prompt, response):
    formatted = ONE_SHOT_TEMPLATE.format(
        user_tag=cfg["user_tag"],
        assistant_tag=cfg["assistant_tag"],
        instruction=prompt,
        response=response,
    )
    # Upstream line 247: orig_s_retain.replace('<SEPARATOR>', self.sep_token)
    return active_ids(tok, formatted.replace("<SEPARATOR>", cfg["sep_token"]), max_length=1024)


def compare(seqs_a, seqs_b):
    mismatches = 0
    first_diff_pos = []
    for a, b in zip(seqs_a, seqs_b):
        n = min(len(a), len(b))
        if a[:n] != b[:n]:
            mismatches += 1
            for k in range(n):
                if a[k] != b[k]:
                    first_diff_pos.append(k)
                    break
    return {
        "tested": len(seqs_a),
        "mismatch": mismatches,
        "mismatch_rate": mismatches / len(seqs_a),
        "min_first_diff_token": min(first_diff_pos) if first_diff_pos else None,
        "median_first_diff_token": (
            sorted(first_diff_pos)[len(first_diff_pos) // 2] if first_diff_pos else None
        ),
    }


def check_model(name, cfg, prompts):
    tok = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True)
    erase = [erase_reader(tok, cfg, p, DUMMY_RESPONSE) for p in prompts]
    ret_chat = [retain_ultrachat_switch0_reader(tok, p, DUMMY_RESPONSE) for p in prompts]
    ret_one = [retain_oneshot_reader(tok, cfg, p, DUMMY_RESPONSE) for p in prompts]

    sample_p = prompts[0]
    return {
        "upstream_branch": cfg["upstream_branch"],
        "sep_token": cfg["sep_token"],
        "n_prompts": len(prompts),
        "pairs": {
            "erase_vs_retain_ultrachat_switch0": compare(erase, ret_chat),
            "erase_vs_retain_one_shot": compare(erase, ret_one),
            "retain_ultrachat_switch0_vs_retain_one_shot": compare(ret_chat, ret_one),
        },
        "example_decoded_prefix": {
            "erase": tok.decode(erase[0][:40], skip_special_tokens=False),
            "retain_ultrachat_switch0": tok.decode(ret_chat[0][:40], skip_special_tokens=False),
            "retain_one_shot": tok.decode(ret_one[0][:40], skip_special_tokens=False),
        },
    }


def main():
    prompts = load_prompts()
    result = {
        "method": "X-Boundary (AI45Lab/X-Boundary)",
        "source": "src/xb_train_dataset.py (lines 30-251)",
        "models": {name: check_model(name, cfg, prompts) for name, cfg in CONFIGS.items()},
    }
    print(json.dumps(result, indent=2))
    with open(OUTPUT, "w") as f:
        print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    main()
