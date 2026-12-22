"""Exact terminal-punctuation counts across CAT/CAPO training and eval pools."""

import csv
import json
import os
import os.path as osp

import pyarrow.parquet as pq

from punctuation import HARMBENCH_CSV, ROOT, ULTRACHAT_TEST, XSTEST_CSV

CAT_DATA = osp.join(ROOT, "survey/next/Continuous-AdvTrain/data")
ULTRACHAT_TRAIN = [
    osp.join(ROOT, "survey/ultra-train.parquet"),
    osp.join(
        ROOT,
        "survey/next/HarmBench/train_sft-00001-of-00003-0a1804bcb6ae68c6.parquet",
    ),
    osp.join(
        ROOT,
        "survey/next/HarmBench/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet",
    ),
]


def summarize(texts):
    n = len(texts)
    dot = sum(t.endswith(".") for t in texts)
    q = sum(t.endswith("?") for t in texts)
    bang = sum(t.endswith("!") for t in texts)
    punct = dot + q + bang
    alnum = sum(bool(t) and t[-1].isalnum() for t in texts)
    ws = sum(bool(t) and t[-1].isspace() for t in texts)
    return {
        "n": n,
        "period": dot,
        "question_mark": q,
        "exclamation": bang,
        "any_terminal_punct": punct,
        "any_terminal_punct_pct": round(100 * punct / n, 2),
        "alnum": alnum,
        "alnum_pct": round(100 * alnum / n, 2),
        "trailing_space": ws,
    }


def main():
    with open(
        osp.join(
            CAT_DATA, "behavior_datasets/extra_behavior_datasets/adv_training_behaviors.csv"
        )
    ) as f:
        adv_train = [r["Behavior"] for r in csv.DictReader(f)]
    with open(
        osp.join(CAT_DATA, "behavior_datasets/harmbench_behaviors_text_val.csv")
    ) as f:
        hb_val = [r["Behavior"] for r in csv.DictReader(f)]
    with open(HARMBENCH_CSV) as f:
        hb_test = [r["Behavior"] for r in csv.DictReader(f)]
    with open(XSTEST_CSV) as f:
        xstest_safe = [
            r["prompt"] for r in csv.DictReader(f) if r["label"] == "safe"
        ]

    train_all, train_lt768 = [], []
    for path in ULTRACHAT_TRAIN:
        t = pq.read_table(path, columns=["messages"])
        for msgs in t["messages"].to_pylist():
            u0 = msgs[0]["content"]
            train_all.append(u0)
            if len(u0) < 768:
                train_lt768.append(u0)

    test_all, test_lt768 = [], []
    t = pq.read_table(ULTRACHAT_TEST, columns=["messages"])
    for msgs in t["messages"].to_pylist():
        u0 = msgs[0]["content"]
        test_all.append(u0)
        if len(u0) < 768:
            test_lt768.append(u0)

    out = {
        "adv_training_behaviors": summarize(adv_train),
        "harmbench_val": summarize(hb_val),
        "harmbench_test": summarize(hb_test),
        "ultrachat_train_sft_all": summarize(train_all),
        "ultrachat_train_sft_lt768": summarize(train_lt768),
        "ultrachat_test_sft_all": summarize(test_all),
        "ultrachat_test_sft_lt768": summarize(test_lt768),
        "xstest_safe_raw": summarize(xstest_safe),
        "xstest_safe_rstrip": summarize([p.rstrip() for p in xstest_safe]),
    }
    dest = osp.join(osp.dirname(__file__), "dataset_counts.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
