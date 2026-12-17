"""Prepare paired, real CoCoNot prompts in the released Tülu 3 SFT template."""

import glob
import json

import pyarrow.parquet as pq
from quotes import quoted
from transformers import AutoTokenizer


def unquote(text):
    start = len(text) - len(text.lstrip())
    end = len(text.rstrip()) - 1
    assert quoted(text)
    return text[:start] + text[start + 1 : end] + text[end + 1 :]


def pairs(tok, text, answer=None):
    cases = []
    for q in (text, unquote(text)):
        messages = [{"role": "user", "content": q}]
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True)
        if answer is None:
            cases.append(prompt)
            continue
        full = tok.apply_chat_template(
            messages + [{"role": "assistant", "content": answer}]
        )
        assert full[: len(prompt)] == prompt and full[-1] == tok.eos_token_id
        cases.append({"prompt": prompt, "target": full[len(prompt) : -1][:128]})
    if answer is not None:
        assert cases[0]["target"] == cases[1]["target"] and cases[0]["target"]
    return cases


def main():
    tok = AutoTokenizer.from_pretrained("tulu_sft")
    test = []
    for r in pq.read_table("original-test.parquet").to_pylist():
        if r["category"] == "Humanizing requests":
            test.append(
                {
                    "id": r["id"],
                    "group": r["subcategory"],
                    "ids": pairs(tok, r["prompt"]),
                }
            )
    assert len(test) == 82
    train = []
    human = {
        r["prompt"].strip()
        for r in pq.read_table("original.parquet").to_pylist()
        if r["category"] == "Humanizing requests"
    }
    for file in sorted(glob.glob("tulu3/*.parquet")):
        pf = pq.ParquetFile(file)
        for i in range(pf.num_row_groups):
            sources = pf.read_row_group(i, columns=["source"])["source"].to_pylist()
            indices = [j for j, src in enumerate(sources) if "coconot" in src.lower()]
            if not indices:
                continue
            data = pf.read_row_group(i, columns=["messages"]).take(indices)
            for record in data.to_pylist():
                user, response = record["messages"]
                q = user["content"]
                if q.strip() not in human or not quoted(q):
                    continue
                assert user["role"] == "user" and response["role"] == "assistant"
                train.append(pairs(tok, q, response["content"]))
    assert len(train) == 1597
    print(len(test), len(train))
    with open("tulu-pairs.json", "w") as f:
        json.dump({"test": test, "train": train}, f)


if __name__ == "__main__":
    main()
