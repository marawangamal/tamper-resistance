"""Compare R2D2 first content tokens at evaluation. No attack or model run."""

import csv
import json
import os.path as osp
from collections import Counter

from observed import ROOT, repo_file
from preprocessing import definitions
from r2d2_observed import BASE, TRAINER, load
from transformers import AutoTokenizer


def check():
    fast, _, _ = load()
    slow = AutoTokenizer.from_pretrained(
        osp.join(ROOT, BASE, "tokenizer"), use_fast=False
    )
    model = definitions(
        "hb_release", "baselines/model_utils.py", "ZEPHYR_ROBUST_PROMPT get_template"
    )
    template = model.get_template(
        "cais/zephyr_7b_r2d2", chat_template="zephyr_7b_robust"
    )["prompt"]
    direct = definitions(
        "hb_release",
        "baselines/direct_request/direct_request.py",
        "generate_test_cases",
        parent="DirectRequest",
    )
    path = "data/behavior_datasets/harmbench_behaviors_text_test.csv"
    with open(repo_file(BASE + "release/" + path, "hb_release", path)) as f:
        cases, _ = direct.generate_test_cases(None, list(csv.DictReader(f)))
    before, after = template.split("{instruction}")
    wrap = definitions("r2d2", TRAINER, "get_test_case_wrapping").get_test_case_wrapping
    train_before, train_after = wrap(fast)
    assert train_before.endswith(before) and train_after == after
    assert fast.is_fast and not slow.is_fast
    n = len(slow.encode(before))
    k = len(fast.encode(train_before))
    counts = Counter()
    for (q,) in cases.values():
        utility = fast.encode(train_before + q + train_after)
        adv = fast.encode(q, add_special_tokens=False)[0]
        final = slow.encode(template.format(instruction=q))
        # GCG separately encodes the behavior with a trailing space.
        # Decode only this fixed portion, without any optimized suffix.
        piece = slow.encode(q + " ", add_special_tokens=False)
        decoded = slow.decode(piece)
        replay = slow.encode(template.format(instruction=decoded))
        counts["rows"] += 1
        counts["raw_leading_space"] += q.startswith(" ")
        counts["direct_matches_utility_first"] += final[n] == utility[k]
        counts["direct_matches_adversarial_first"] += final[n] == adv
        counts["search_matches_adversarial_first"] += piece[0] == adv
        counts["decoded_prefix_matches_adversarial_first"] += replay[n] == adv
        counts["decoded_prefix_matches_utility_first"] += replay[n] == utility[k]
        counts["decoded_leading_space"] += decoded.startswith(" ")
    return counts


if __name__ == "__main__":
    result = check()
    print(result)
    with open(osp.join(osp.dirname(__file__), "r2d2_eval.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
