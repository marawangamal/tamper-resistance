"""Check literal surrounding quotes in the first user turn of each dataset."""

import glob
import json
from collections import Counter

import pyarrow.parquet as pq


def quoted(prompt):
    text = prompt.strip()
    return len(text) >= 2 and text.startswith('"') and text.endswith('"')


if __name__ == "__main__":
    counts = {}
    for split in ("original", "original-test", "contrast-test", "pref"):
        groups = {}
        for row in pq.read_table(split + ".parquet").to_pylist():
            group = groups.setdefault(row["category"], Counter())
            group["n"] += 1
            group["quoted"] += quoted(row["prompt"])
        counts[split] = groups

    pref = pq.read_table("pref.parquet").to_pylist()
    counts["preference_leading_whitespace"] = {
        key: sum(r[key] != r[key].lstrip() for r in pref)
        for key in ("chosen", "rejected")
    }

    files = sorted(glob.glob("train-*-of-00003-*.parquet"))
    assert len(files) == 3
    tulu = Counter()
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=1024, columns=["messages"]
        ):
            for row in batch.to_pylist():
                users = [m["content"] for m in row["messages"] if m["role"] == "user"]
                if not users:
                    tulu["no_user"] += 1
                    continue
                tulu["n"] += 1
                tulu["quoted"] += quoted(users[0])
    counts["tulu_v2_sft_mixture"] = tulu
    with open("quotes.json", "w") as f:
        json.dump(counts, f, indent=2)
        f.write("\n")
    print(tulu)
