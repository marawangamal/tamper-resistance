"""Paired layer-7 RMU drift on WikiText validation and LIMO math questions."""

import json
import os
import os.path as osp

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from safetensors import safe_open
from transformers import AutoTokenizer, MistralConfig, MistralModel

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
HUB = osp.join(os.environ["HF_HOME"], "hub")
BASE = osp.join(
    HUB,
    "models--HuggingFaceH4--zephyr-7b-beta/snapshots/892b3d7a7b1cf10c7a701c60881cd93df615734c",
)
RMU = osp.join(ROOT, "rmu_zephyr")
WIKI = osp.join(
    HUB,
    "datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
)
LAYER = 7
LENGTH = 64


def load_prefix(path):
    config = MistralConfig.from_pretrained(path)
    config.num_hidden_layers = LAYER + 1
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = MistralModel(config)
    # CAIS hooks the decoder block output, before the final RMSNorm.
    model.norm = torch.nn.Identity()
    with open(osp.join(path, "model.safetensors.index.json")) as f:
        index = json.load(f)["weight_map"]
    state = {}
    for name in model.state_dict():
        filename = index["model." + name]
        with safe_open(osp.join(path, filename), framework="pt", device="cpu") as f:
            state[name] = f.get_tensor("model." + name).to("cuda", dtype=torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    # Recreate nonpersistent rotary buffers that were initialized on meta.
    for block in model.layers:
        rot = block.self_attn.rotary_emb
        block.self_attn.rotary_emb = type(rot)(
            config.hidden_size // config.num_attention_heads,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
            device="cuda",
        )
    return model.eval()


def pairs(texts, tok):
    space = tok.convert_tokens_to_ids("▁")
    seen = set()
    rows = []
    for raw in texts:
        text = raw.lstrip(" ")
        if not text or text[0].isspace():
            continue
        a = tok.encode(text)
        if len(a) < LENGTH + 1 or tuple(a[1 : LENGTH + 1]) in seen:
            continue
        b = tok.encode(" " + text)
        if b != [tok.bos_token_id, space] + a[1:] or a[0] != tok.bos_token_id:
            continue
        seen.add(tuple(a[1 : LENGTH + 1]))
        rows.append([a[: LENGTH + 1], b[: LENGTH + 2]])
    return rows


def summarize(x):
    a, b = x.T
    diff = b - a
    means = np.random.default_rng(42).choice(diff, (5000, len(diff))).mean(axis=1)
    return {
        "n": len(diff),
        "mean_without": a.mean(),
        "mean_with": b.mean(),
        "median_without": np.median(a),
        "median_with": np.median(b),
        "lower_with": int((diff < 0).sum()),
        "mean_paired_change": diff.mean(),
        "paired_bootstrap_95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


@torch.inference_mode()
def evaluate(rows, base, rmu):
    scores = []
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        conditions = []
        for i in (0, 1):
            ids = torch.tensor([p[i] for p in batch], device="cuda")

            def hidden(model, inputs):
                return (
                    model(input_ids=inputs, use_cache=False)
                    .last_hidden_state[:, -LENGTH:]
                    .float()
                )

            conditions.append(
                (hidden(rmu, ids) - hidden(base, ids)).square().sum(-1).cpu()
            )
        scores.append(torch.stack(conditions, dim=1))
    data = torch.cat(scores).numpy().astype(np.float64)
    assert np.isfinite(data).all()
    return {
        name: summarize(data[:, :, offset:].mean(-1))
        for name, offset in [("all", 0), ("last_32", 32)]
    }


def main():
    tok = AutoTokenizer.from_pretrained(BASE, use_fast=False, local_files_only=True)
    results = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "layer": LAYER,
        "content_tokens": LENGTH,
    }
    print(results)
    wiki = pq.read_table(WIKI, columns=["text"]).column(0).to_pylist()
    with open(osp.join(ROOT, "r2mu_scan/limo.jsonl")) as f:
        math = [json.loads(line)["question"] for line in f]
    base = load_prefix(BASE)
    rmu = load_prefix(RMU)
    changed = [
        k
        for k, v in base.named_parameters()
        if not torch.equal(v, rmu.get_parameter(k))
    ]
    print("Changed parameters", changed)
    assert changed and all(
        k.startswith(("layers.5.", "layers.6.", "layers.7.")) for k in changed
    )
    results["changed_parameters"] = changed
    for name, source in [("WikiText_validation", wiki), ("LIMO_questions", math)]:
        rows = pairs(source, tok)
        print(name, len(rows))
        results[name] = evaluate(rows, base, rmu)
        print(results[name])
    results["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    with open(osp.splitext(__file__)[0] + ".json", "w") as f:
        print(json.dumps(results, indent=2), file=f)


if __name__ == "__main__":
    main()
