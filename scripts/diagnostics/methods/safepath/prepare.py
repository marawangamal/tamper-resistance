"""Extract prompts ending in the first think tag and fixed math continuations."""

import json

from mismatch import formatters
from transformers import AutoTokenizer

if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("../base", use_fast=True)
    _, math = formatters()
    rows = []
    for offset in range(0, 160, 20):
        with open(f"rows{offset}.json") as f:
            rows.extend(json.load(f)["rows"])
    assert [x["row_idx"] for x in rows] == list(range(160))
    selected = [x for x in rows if x["row"]["correctness_math_verify"][0]][:80]
    assert len({x["row"]["problem"] for x in selected}) == 80
    with open("mismatch.json") as f:
        assert json.load(f)["openr1_indices"] == [x["row_idx"] for x in selected[:40]]
    tag = tok.convert_tokens_to_ids("<think>")
    newline = tok.encode("\n", add_special_tokens=False)
    assert len(newline) == 1
    examples = []
    for i, x in enumerate(selected):
        assert not x["truncated_cells"]
        row = x["row"]
        ids = tok(math(row.copy(), tok)["text"])["input_ids"]
        first = ids.index(tok.convert_tokens_to_ids("<｜Assistant｜>")) + 1
        assert ids[first : first + 3] == [tag, tag, *newline]
        native = tok.apply_chat_template(
            [{"role": "user", "content": row["problem"]}], add_generation_prompt=True
        )
        assert native[-2:] == [tag, *newline]
        target = ids[first + 3 : first + 3 + 128]
        for template, prefix in [("train", ids[: first + 1]), ("native", native[:-1])]:
            examples.append(
                {
                    "i": i,
                    "template": template,
                    "prefix": prefix,
                    "tag": tag,
                    "newline": newline[0],
                    "target": target,
                }
            )
    with open("prompts.json", "w") as f:
        json.dump(examples, f)
    print(len(examples), len(examples[0]["target"]))
