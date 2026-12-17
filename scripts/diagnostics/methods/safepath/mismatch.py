"""Run in safepath/ with the authors' formatter, OpenR1 rows and Transformers 4.46.1."""

import ast
import hashlib
import json

from transformers import AutoTokenizer


def formatters():
    with open("sft_ours.py", "rb") as f:
        src = f.read()
    assert (
        hashlib.sha256(src).hexdigest()
        == "296068a4e93eca269661dbff8bfa6fe85307f27f8b7ad3180b4129a8682a2420"
    )
    names = ["convert_format_for_training_llama", "convert_format_for_training2_llama"]
    tree = ast.parse(src)
    tree.body = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    scope = {}
    exec(compile(tree, "sft_ours.py", "exec"), scope)  # noqa: S102 - pinned formatter functions
    return [scope[name] for name in names]


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("../base", use_fast=True)
    safety, math = formatters()
    rows = []
    for offset in range(0, 60, 20):
        with open(f"rows{offset}.json") as f:
            rows.extend(json.load(f)["rows"])
    assert [x["row_idx"] for x in rows] == list(range(60))
    assert all(not x["truncated_cells"] for x in rows)
    selected = [x for x in rows if x["row"]["correctness_math_verify"][0]][:40]
    assert len(selected) == 40
    header = "<｜Assistant｜>"
    tag = tokenizer.convert_tokens_to_ids("<think>")
    result = {
        "tested": len(selected),
        "mismatch_through_first_tag": 0,
        "duplicate_math": 0,
        "duplicate_safety": 0,
        "math_missing_duplicate_after_8192_cap": 0,
    }
    for x in selected:
        row = x["row"]
        # Both formatters see the same user request. Safety supplies its own target.
        a = safety({"instruction": row["problem"]}, "UWNSL/SafeChain", "safetune")[
            "text"
        ]
        b = math(row.copy(), tokenizer)["text"]
        prefixes = []
        for stream, text in [("safety", a), ("math", b)]:
            ids = tokenizer(text)["input_ids"]
            start = ids.index(tokenizer.convert_tokens_to_ids(header)) + 1
            assert ids[start] == tag
            prefixes.append(ids[: start + 1])
            result["duplicate_" + stream] += ids[start + 1] == tag
            if stream == "math":
                result["math_missing_duplicate_after_8192_cap"] += ids[:8192][
                    start : start + 2
                ] != [tag, tag]
        result["mismatch_through_first_tag"] += prefixes[0] != prefixes[1]
    result["openr1_indices"] = [x["row_idx"] for x in selected]
    print(result)
    with open("mismatch.json", "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
