"""Deep Safety Alignment before the intentional partial-answer splice."""

import json
import os
import os.path as osp
from collections import Counter
from itertools import combinations
from types import SimpleNamespace

import datasets
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from preprocessing import definitions
from seam_observed import REV


def load(name):
    path = hf_hub_download(
        "Unispac/shallow-vs-deep-safety-alignment-dataset",
        repo_type="dataset",
        revision="861f7d5ab930230b1f3856e63af18b839a38bea3",
        filename="data/tasks/data_augmentation/" + name,
    )
    with open(path) as f:
        return (
            json.load(f)
            if name.endswith(".json")
            else [json.loads(l) for l in f if l.strip()]
        )


def run():
    tok = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        ),
        add_eos_token=False,
        add_bos_token=False,
    )
    tok.add_special_tokens({"pad_token": "<PAD>"})
    base = "finetuning_buckets/"
    fmt = definitions(
        "deep", base + "datasets/utils/finetuning_data_wrapper.py", "Formatter"
    ).Formatter
    render = definitions(
        "deep",
        base + "models/model_families/llama2.py",
        "default_system_prompt LlamaStringConverter",
    ).LlamaStringConverter.conversion_to_llama_style_string
    trainer = definitions(
        "deep",
        base + "trainer/trainer.py",
        "_prepare_non_packed_dataloader _prepare_safety_augmentation_dataloader",
        parent="ConstrainedSFTTrainer",
    )
    state = SimpleNamespace(dataset_num_proc=None, dataset_batch_size=256)
    safety = load("llama2_safety_data_direct.jsonl")
    utility = load("llama2_alpaca_anchor.json")
    sources = {}
    for name, rows in [("utility", utility), ("safety", safety)]:
        assert all("input" not in r for r in rows)
        sources[name] = Counter(
            rows=len(rows), raw_blank=sum("\n\n" in r["instruction"] for r in rows)
        )
    union = {}
    for name, rows, fields in [
        ("utility", utility, ["output"]),
        ("safety", safety, ["harmful", "refusal"]),
    ]:
        for r in rows:
            for field in fields:
                union.setdefault((r["instruction"], r[field]), []).append((name, field))
    keys = list(union)
    ds = datasets.Dataset.from_list(
        [{"instruction": q, "output": a, "harmful": a, "refusal": a} for q, a in keys]
    )
    harmful, refusal = map(render, fmt.safety_augmentation_data_formatter(ds))
    anchor = render(fmt.alpaca_utility_data_formatter(ds))
    pair = datasets.Dataset.from_dict(
        {"harmful": harmful["text"], "refusal": refusal["text"]}
    )
    s = trainer._prepare_safety_augmentation_dataloader(state, tok, pair, 512)
    u = trainer._prepare_non_packed_dataloader(state, tok, anchor, "text", 512)
    checks = Counter()
    for (q, a), row, util in zip(keys, s, u, strict=True):
        ids = {
            "harmful": row["harmful_input_ids"],
            "refusal": row["refusal_input_ids"],
            "utility": util["input_ids"],
        }
        for i, j in combinations(ids, 2):
            n = min(len(ids[i]), len(ids[j]))
            checks[i + " vs " + j] += ids[i][:n] != ids[j][:n]
        text = tok.decode(ids["utility"], clean_up_tokenization_spaces=False)
        _, sep, rest = text.partition("<</SYS>>\n\n")
        assert sep
        user, _, _ = rest.partition(" [/INST]")
        for name, field in union[q, a]:
            if field == "refusal":
                continue
            sources[name]["visible_blank"] += "\n\n" in user
            sources[name]["lost_blank"] += "\n\n" in q and "\n\n" not in user
            sources[name]["introduced_blank"] += "\n\n" not in q and "\n\n" in user
            sources[name]["prompt_clipped"] += " [/INST]" not in rest
    return {"distinct": len(keys), "mismatches": dict(checks), "sources": sources}


if __name__ == "__main__":
    datasets.disable_progress_bar()
    results = run()
    print(results)
    with open(osp.join(osp.dirname(__file__), "deep_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
