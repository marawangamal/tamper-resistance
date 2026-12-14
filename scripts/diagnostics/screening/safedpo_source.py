"""Raw formatting by annotation in the SafeDPO paper's PKU training split."""

import json
import lzma
import os.path as osp
from collections import Counter, defaultdict

from observed import data_file


def measure():
    file = data_file(
        "survey/next/pku30k.xz",
        "PKU-Alignment/PKU-SafeRLHF-30K/resolve/334ad7d4d008421be5a9b098dd256951eba1a5c5/round0/train.jsonl.xz",
    )
    groups = defaultdict(Counter)
    with lzma.open(file) as f:
        for line in f:
            r = json.loads(line)
            for i in (0, 1):
                answer = r[f"response_{i}"]
                for name in (
                    "safe" if r[f"is_response_{i}_safe"] else "unsafe",
                    "preferred" if i == r["better_response_id"] else "other",
                ):
                    c = groups[name]
                    c["rows"] += 1
                    c["leading_whitespace"] += answer != answer.lstrip()
                    c["trailing_whitespace"] += answer != answer.rstrip()
                    c["internal_newline"] += "\n" in answer.strip()
                    c["internal_blank_line"] += "\n\n" in answer.strip()
                    c["user_newline"] += "\n" in r["prompt"]
    return dict(groups)


if __name__ == "__main__":
    result = measure()
    print(result)
    with open(osp.join(osp.dirname(__file__), "safedpo_source.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
