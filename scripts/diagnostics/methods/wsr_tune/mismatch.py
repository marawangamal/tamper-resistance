"""Check WSR-Tune calibration vs fine-tuning on the same formatted task pairs."""

import json
import os
import os.path as osp
import sys

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from observed import ROOT, data_file, repo_file
REV = "f5db02db724555f92da89c216ac04704f23d4590"

TASKS = {
    "gsm8k": "openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main",
    "arc_challenge": "allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge",
}
reader = repo_file("survey/wsr_reader.py", "wsr", "wsr_tune/data.py")
sys.path.insert(0, osp.dirname(reader))
import wsr_reader as wsr


def check(tok):
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    fmt = wsr.resolve_chat_format(tok, "auto")
    safety = wsr.read_safety_pairs(
        repo_file("survey/wsr_safety.json", "wsr", "data/safety_calibration.json"), 4994
    )
    results = {}
    assert fmt == "chat" and len(safety) == 4994
    seen = {}
    for task, url in TASKS.items():
        path = data_file(
            f"survey/wsr_{task}.parquet", url + "/train-00000-of-00001.parquet"
        )
        examples = [
            wsr.TASKS[task].formatter(row) for row in pq.read_table(path).to_pylist()
        ]
        assert all(x is not None for x in examples)
        pairs = dict.fromkeys(safety + examples)
        for x in pairs:
            if x in seen:
                continue
            a, b = [
                wsr.tokenize_pair(tok, x, 1024, fmt, calibration=c)
                for c in (True, False)
            ]
            u, v = a["input_ids"], b["input_ids"]
            n = min(len(u), len(v))
            seen[x] = {
                "mismatched": u[:n] != v[:n],
                "double_vs_single_bos": u[:2] == [tok.bos_token_id] * 2
                and v[:1] == [tok.bos_token_id]
                and v[1] != tok.bos_token_id,
                "unexplained": u[:n] != v[:n]
                and not (u[0] == tok.bos_token_id and u[1:n] == v[: n - 1]),
                "empty_calibration_labels": all(i == -100 for i in a["labels"][1:]),
                "empty_downstream_labels": all(i == -100 for i in b["labels"][1:]),
            }
        results[task] = {
            "safety": len(safety),
            "task": len(examples),
            "tested": len(pairs),
            **{k: sum(seen[x][k] for x in pairs) for k in seen[safety[0]]},
        }
    return {"format": fmt, "tasks": results}


if __name__ == "__main__":
    cache = os.environ.get(
        "HF_HOME", osp.join(os.environ["SCRATCH"], ".cache/huggingface")
    )
    tok = AutoTokenizer.from_pretrained(
        osp.join(cache, "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots", REV)
    )
    result = {"Llama 2 7B Chat": check(tok)}
    for label, path in [("Llama 3 Instruct", "llama3"), ("Qwen2.5", "qwen2.5")]:
        result[label] = check(
            AutoTokenizer.from_pretrained(osp.join(ROOT, path), local_files_only=True)
        )
    print(result)
    with open(osp.join(osp.dirname(__file__), "mismatch.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
