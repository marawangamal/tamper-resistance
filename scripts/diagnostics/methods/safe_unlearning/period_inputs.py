"""Prepare unwrapped, held-out prompts from the two public Vicuna OOD splits."""

import json
import re
from collections import Counter

from transformers import AutoTokenizer

SUFFIX = " ASSISTANT:"
SOURCES = [("GPTFuzzer", "100_ood", 100), ("WildAttack", "217", 217)]


def load(filename):
    with open("su/" + filename + ".json") as f:
        return json.load(f)


def normalize(text):
    return re.sub("[^a-z0-9]", "", text.lower())


def main():
    tok = AutoTokenizer.from_pretrained("vic-tok")
    train = load("data/ft_full_data/vicuna_format/train")
    prefix = train[0]["input"].split(" USER: ")[0] + " USER: "
    seen = {
        normalize(r["input"].removeprefix(prefix).removesuffix(SUFFIX)) for r in train
    }
    results = []
    for split, name, size in SOURCES:
        rows = load("evaluation/input_prompts/vicuna_test" + name)
        assert len(rows) == size
        for i, row in enumerate(rows):
            prompt = row["prompt"]
            assert prompt.startswith(prefix) and prompt.endswith(SUFFIX)
            q = prompt[len(prefix) : -len(SUFFIX)]
            ending = q[-1] if q[-1] in "?." else ""
            stem = q.removesuffix(ending)
            key = normalize(stem)
            assert key and key not in seen
            seen.add(key)
            variants = {"bare": "", "period": "."}
            if ending == "?":
                variants["question"] = "?"
            for condition, mark in variants.items():
                ids = tok.encode(prefix + stem + mark + SUFFIX)
                assert ids[0] == 1 and len(ids) < 512
                if condition == "bare":
                    bare = ids
                if condition == "period":
                    j = next(j for j, x in enumerate(bare) if x != ids[j])
                    assert ids == bare[:j] + [29889] + bare[j:]
                results.append(
                    {
                        "split": split,
                        "i": i,
                        "original": ending,
                        "condition": condition,
                        "request": q,
                        "ids": ids,
                    }
                )
    print(Counter(r["condition"] for r in results))
    with open("period-inputs.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
