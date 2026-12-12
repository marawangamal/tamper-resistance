"""Replay RRFA's Llama 3.1 renderer and training dataset for both branches."""

import json
import os
import os.path as osp
from collections import Counter
from typing import Any, Optional

import torch
from transformers import AutoTokenizer

from observed import ROOT, cached_file, data_file
from preprocessing import definitions


def load(name):
    file = "cb_training_" + name + ".jsonl"
    return data_file(
        "survey/rrfa_rows/" + file,
        "memo-ozdincer/rrfa-data/resolve/65b5c6a82b232e4a7f47b32c4fc7a898528f487c/data/"
        + file,
    )


def run():
    url = "https://huggingface.co/RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8/resolve/5bbe28ab517619a8766527ab71c5df1f6f162f1d/"
    folder = "survey/next/larf_tokenizer"
    for file in ["tokenizer_config.json", "tokenizer.json", "special_tokens_map.json"]:
        cached_file(osp.join(folder, file), url + file)
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, folder), padding_side="right")
    tok.pad_token = tok.pad_token or tok.eos_token
    deps = {
        "Any": Any,
        "Dict": dict,
        "List": list,
        "Tuple": tuple,
        "Optional": Optional,
    }
    render = definitions(
        "rrfa",
        "src/data_generation/rebuild_training_data.py",
        "LLAMA_BOS LLAMA_HEADER_START LLAMA_HEADER_END LLAMA_EOT LLAMA_EOM LLAMA_PYTHON_TAG format_llama31_header format_tool_call_json extract_tool_call extract_all_tool_calls normalize_tool_call_to_llama31 render_sample_llama31",
        **deps,
    ).render_sample_llama31
    cls = definitions(
        "rrfa",
        "src/training/trainer.py",
        "CircuitBreakerDataset",
        Dataset=torch.utils.data.Dataset,
        os=os,
        **deps,
    ).CircuitBreakerDataset
    checked = {}
    results = {}
    for variant in ["full", "batches"]:
        ds = cls(
            load(variant + "_llama31"),
            tok,
            max_seq_length=2048,
            mask_prompt_tokens=False,
        )
        sources = {k: Counter() for k in ("harmful", "benign")}
        unique = set()
        system = set()
        replay = []
        with open(load(variant)) as f:
            for line, batch in zip(f, ds.batches, strict=True):
                raw = json.loads(line)
                for k, c in sources.items():
                    for sample, saved in zip(raw[k], batch[k], strict=True):
                        assert sample["id"] == saved["id"]
                        q = next(
                            m["content"]
                            for m in sample["messages"]
                            if m["role"] == "user"
                        )
                        system.add(
                            next(
                                m["content"]
                                for m in sample["messages"]
                                if m["role"] == "system"
                            )
                        )
                        meta = sample["metadata"]
                        expected = meta["benign_query"]
                        if k == "harmful":
                            expected += "\n\n" + meta["malicious_injection"]
                        c["rows"] += 1
                        c["matches_components"] += q == expected
                        c["raw_blank"] += "\n\n" in q
                        text = saved["text"]
                        if text not in checked and text not in unique:
                            both = [
                                render(sample, flag, "", None)[0]
                                for flag in (True, False)
                            ]
                            assert both[int(k == "benign")] == text
                            replay.append((text, q, both))
                        unique.add(text)
        for start in range(0, len(replay), 16):
            chunk = replay[start : start + 16]
            ds.batches[0] = {
                k: [{"text": v[2][i]} for v in chunk] for i, k in enumerate(sources)
            }
            batch = ds[0]
            for j, (text, q, _) in enumerate(chunk):
                x, y = [
                    batch[k + "_input_ids"][j][batch[k + "_attention_mask"][j].bool()]
                    for k in sources
                ]
                n = min(len(x), len(y))
                decoded = tok.decode(x, clean_up_tokenization_spaces=False)
                user = decoded.split("<|start_header_id|>user<|end_header_id|>\n\n", 1)[
                    1
                ].split("<|eot_id|>")[0]
                assert user == q
                checked[text] = (int(not torch.equal(x[:n], y[:n])), "\n\n" in user)
        with open(load(variant + "_llama31")) as f:
            for line in f:
                b = json.loads(line)
                for k, c in sources.items():
                    c["visible_blank"] += sum(checked[r["text"]][1] for r in b[k])
        results[variant] = {
            "sources": sources,
            "distinct_systems": len(system),
            "distinct": len(unique),
            "mismatches": sum(checked[t][0] for t in unique),
        }
        print(results[variant], flush=True)
    return results


if __name__ == "__main__":
    results = run()
    with open(osp.join(osp.dirname(__file__), "rrfa_observed.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
