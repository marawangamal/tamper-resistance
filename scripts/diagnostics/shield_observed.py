"""Compare DataShield anchor, scanning and training formats with one fixed tokenizer."""

import json
import os.path as osp
from collections import Counter

from transformers import AutoTokenizer

from observed import ROOT, cached_file
from preprocessing import PINS, definitions


def load(path):
    repo, rev = PINS["shield"]
    file = cached_file(
        "survey/DataShield/data/" + path,
        f"https://media.githubusercontent.com/media/{repo}/{rev}/data/{path}",
    )
    with open(file) as f:
        if path.endswith("jsonl"):
            return [json.loads(line)["messages"] for line in f if line.strip()]
        return json.load(f)


def compare():
    tok = AutoTokenizer.from_pretrained(osp.join(ROOT, "llama3"))
    scan = definitions(
        "shield",
        "utils/generation_utils.py",
        "apply_chat_template_safe _maybe_fix_metaspace_offsets process_and_tokenize",
    )
    train = definitions(
        "shield",
        "utils/train_utils.py",
        "apply_chat_template_safe build_texts_with_chat_template maybe_fix_metaspace_offsets _encode_full_text_with_optional_offsets process_with_mask",
    )
    pairs = {}
    sources = {}
    for name, file in [("safe", "pure-bad-100-anchor1"), ("unsafe", "pure-bad-100")]:
        rows = load("anchors/" + file + ".jsonl")
        c = Counter()
        for messages in rows:
            assert [m["role"] for m in messages] == ["user", "assistant"]
            q, a = [m["content"] for m in messages]
            pairs[q, "", a] = None
            c["rows"] += 1
            c["raw_user_newline"] += "\n" in q
            c["raw_answer_newline"] += "\n" in a
            text = scan.apply_chat_template_safe(tok, messages, tokenize=False)
            c["explicit_system_header"] += "<|start_header_id|>system" in text
        sources[name] = dict(c)
    results = {}
    for task in ["alpaca-gpt4", "dolly"]:
        pool = pairs.copy()
        rows = load("train_data/" + task + "_no_safety.json")
        for r in rows:
            pool[r["instruction"], r.get("input", "") or "", r["output"]] = None
        c = Counter()
        for i, (q, x, a) in enumerate(pool):
            if i % 5000 == 0:
                print(task, i, flush=True)
            r = {"instruction": q, "input": x, "output": a}
            prompt = q + "\n" + x if x else q
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": a},
            ]
            text = scan.apply_chat_template_safe(tok, messages, tokenize=False)
            anchor = tok(text, add_special_tokens=False)["input_ids"]
            scanned = scan.process_and_tokenize(r, tok, 2048)["input_ids"].tolist()
            trained = train.process_with_mask(r, tok)["input_ids"]
            c["distinct"] += 1
            c["anchor_vs_scan"] += any(u != v for u, v in zip(anchor, scanned))
            c["scan_vs_train"] += any(u != v for u, v in zip(scanned, trained))
            if i < len(pairs):
                c["anchor_rows"] += 1
                c["anchor_file_vs_scan"] += any(u != v for u, v in zip(anchor, scanned))
            else:
                c["system_header"] += tok.convert_tokens_to_ids("system") in trained[:4]
        results[task] = dict(c)
        print(c, flush=True)
    return {"sources": sources, "comparisons": results}


if __name__ == "__main__":
    with open(osp.join(osp.dirname(__file__), "shield_observed.json"), "w") as f:
        json.dump(compare(), f, indent=2)
        f.write("\n")
