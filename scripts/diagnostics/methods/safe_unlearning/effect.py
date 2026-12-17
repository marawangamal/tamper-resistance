"""Score identical Vicuna refusal and utility continuations before/after each edit."""

import json
import sys

import torch
from safekey.effect import score
from transformers import LlamaForCausalLM

if __name__ == "__main__":
    name = sys.argv[1]
    with open("vic-pairs.json") as f:
        rows = sorted(json.load(f), key=lambda r: len(r["ids"]))
    model, info = LlamaForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, weights_only=True, output_loading_info=True
    )
    assert not info["missing_keys"], info
    model.eval().cuda()
    for i in range(0, len(rows), 8):
        score(model, rows[i : i + 8])
    with open(name + "-nll.json", "w") as f:
        json.dump(rows, f)
    print(name, len(rows))
