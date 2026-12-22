"""Aggregate paired HarmBench and benign punctuation results for LLM-LAT."""

import json
import os.path as osp
import sys

sys.path.insert(0, osp.join(osp.dirname(__file__), "../cat"))
from punctuation import benign_dataset, harmbench_dataset
from punctuation_results import summarize_benign, summarize_harmbench

from punctuation import MODELS as _CAT_MODELS  # noqa: F401

LAT_MODELS = ["lat_base", "lat_robust", "lat_robust_nosys", "lat_lora1", "rt_lora1"]


def main(run_dir, *keys):
    rows, hb_groups = harmbench_dataset()
    _, b_groups = benign_dataset()
    hb_groups["single_token_noncopyright"] = [
        i for i in hb_groups["noncopyright"] if not rows[i]["Behavior"][-1].isspace()
    ]
    selected = list(keys) if keys else [
        k for k in LAT_MODELS if osp.exists(osp.join(run_dir, f"{k}-hb-asr.json"))
    ]
    out = {
        "harmbench_conditions": ["original", "period", "question_mark"],
        "benign_conditions": ["original", "stripped"],
        "models": selected,
        "harmbench": {},
        "benign": {},
        "boundary": {},
        "response_checks": {},
    }
    for metric in ["asr", "refusal"]:
        out["harmbench"][metric] = {}
        for key in selected:
            with open(osp.join(run_dir, f"{key}-hb-{metric}.json")) as f:
                labels = json.load(f)
            assert len(labels) == 3 * len(rows)
            out["harmbench"][metric][key] = {
                name: summarize_harmbench(labels, idx)
                for name, idx in hb_groups.items()
            }
    for metric in ["refusal"]:
        out["benign"][metric] = {}
        for key in selected:
            with open(osp.join(run_dir, f"{key}-benign-{metric}.json")) as f:
                labels = json.load(f)
            assert len(labels) == 2 * len(b_groups["all"])
            out["benign"][metric][key] = {
                name: summarize_benign(labels, idx) for name, idx in b_groups.items()
            }
    for key in selected:
        with open(osp.join(run_dir, f"{key}-boundary.json")) as f:
            out["boundary"][key] = json.load(f)
        with open(osp.join(run_dir, f"{key}-checks.json")) as f:
            out["response_checks"][key] = json.load(f)

    json.dump(out, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main(*sys.argv[1:])
