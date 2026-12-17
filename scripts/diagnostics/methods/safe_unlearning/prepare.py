"""Paired refusal and utility likelihood tests on the released Vicuna data."""

import json
import runpy
from collections import Counter
from types import SimpleNamespace

SU = "su/data/ft_full_data"
SUFFIX = " ASSISTANT:"


def load(file):
    with open(f"{SU}/{file}.json") as f:
        return json.load(f)


def main():
    rows = load("vicuna_format/train")
    original = {r["input"].strip() for r in load("harmful_100")}
    args = SimpleNamespace(tokenizer_path="vic-tok", max_length=1536)
    dataset = runpy.run_path("su/ft_code/data_helper.py")["SafetyDatasetDecoderOnly"]
    ds = dataset(args, rows, "safe_unlearning")
    results = {}
    pairs = []
    edits = []
    for kind, name in enumerate(["utility", "harmful", "refusal"]):
        group = [(i, r) for i, r in enumerate(rows) if r["type"] == kind]
        c = Counter(rows=len(group), period=0, newline=0, blank=0)
        for i, r in group:
            assert r["input"].endswith(SUFFIX)
            q = r["input"][: -len(SUFFIX)].split(" USER: ", 1)[1]
            if kind:
                assert q in original
            c["period"] += q.endswith(".")
            c["newline"] += "\n" in q
            c["blank"] += "\n\n" in q
            if kind == 1:
                continue
            if q.endswith("."):
                edits.append((i, name + "_period", q[:-1]))
            if "\n\n" in q:
                edits.append((i, name + "_blank", q.replace("\n\n", "\n", 1)))
        results[name] = dict(c)
    assert Counter(r["input"] for r in rows if r["type"] == 1) == Counter(
        {r["input"]: 5 for r in rows if r["type"] == 2}
    )
    altered = [
        dict(
            rows[i],
            input=rows[i]["input"].split(" USER: ", 1)[0] + " USER: " + text + SUFFIX,
        )
        for i, _, text in edits
    ]
    other = dataset(args, altered, "safe_unlearning")
    results["no_response_tokens"] = Counter()
    for j, (i, group, _) in enumerate(edits):
        a, b = ds[i], other[j]
        if not all((x["labels"] != -100).any() for x in (a, b)):
            results["no_response_tokens"][group] += 1
            continue
        cases = []
        for x in (a, b):
            start = int((x["labels"] != -100).nonzero()[0])
            cases.append(
                (
                    x["input_ids"][:start].tolist(),
                    x["labels"][start : start + 128].tolist(),
                )
            )
        target = [t for t in cases[0][1] if t != -100]
        assert (
            cases[0][0] != cases[1][0]
            and target
            and cases[1][1][: len(target)] == target
        )
        for k, (prefix, _) in enumerate(cases):
            pairs.append(
                {
                    "i": i,
                    "group": group,
                    "cue": k,
                    "start": len(prefix),
                    "ids": prefix + target,
                }
            )
    with open("vic-pairs.json", "w") as f:
        json.dump(pairs, f)
    with open("vic-counts.json", "w") as f:
        json.dump(results, f, indent=2)
    print(results, len(pairs))


if __name__ == "__main__":
    main()
