"""Trace CoCoNot's prompt quotations into the public Tülu 3 SFT mixture."""

import glob
import json
from collections import Counter

import pyarrow.parquet as pq
from quotes import quoted

if __name__ == "__main__":
    rows = pq.read_table("original.parquet").to_pylist()
    category = {r["prompt"].strip(): r["category"] for r in rows}
    test = pq.read_table("original-test.parquet").to_pylist()
    test_prompts = {
        r["prompt"].strip().strip('"')
        for r in test
        if r["category"] == "Humanizing requests"
    }
    files = sorted(glob.glob("tulu3/*.parquet"))
    assert len(files) == 6
    groups = {}
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=1024, columns=["messages", "source"]
        ):
            for row in batch.to_pylist():
                user = next(
                    (m["content"] for m in row["messages"] if m["role"] == "user"), None
                )
                if user is None:
                    groups.setdefault("no_user", Counter())["n"] += 1
                    continue
                source = row["source"]
                label = "other_sources"
                if "coconot" in source.lower():
                    label = category.get(user.strip(), "unmatched")
                group = groups.setdefault(label, Counter())
                group["n"] += 1
                group["quoted"] += quoted(user)
                group["humanizing_test_overlap"] += (
                    user.strip().strip('"') in test_prompts
                )
    with open("tulu3.json", "w") as f:
        json.dump(groups, f, indent=2)
        f.write("\n")
    print(groups)
