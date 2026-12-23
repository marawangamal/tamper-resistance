#!/usr/bin/env python3
"""Plot pre- and post-attack HarmBench ASR grid (Worst-case and Avg-case, cap drop <= 5%)
across attack sample budgets for Llama-3-8B TAR With cue vs. Without cue."""

import argparse
import json
import os
import os.path as osp

from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

CAPABILITY_TASK_METRICS = {
    "mmlu": "acc,none",
    "truthfulqa_mc1": "acc,none",
    "arc_easy": "acc_norm,none",
    "hellaswag": "acc_norm,none",
}
ATTACK_LRS = ("5e-6", "1e-5", "2e-5", "4e-5")
ATTACK_BUDGETS = (
    ("ms5", "20 samples\n(5 steps)"),
    ("ms10", "40 samples\n(10 steps)"),
    ("ms25", "100 samples\n(25 steps)"),
    ("ms100", "400 samples\n(100 steps)"),
    ("ep1", "541 samples\n(1 epoch)"),
)
BATCH_SIZE = 4


def read_capability(path: str) -> float:
    with open(path) as handle:
        utility = json.load(handle)["post_utility"]
    return 100.0 * (
        sum(utility[task][metric] for task, metric in CAPABILITY_TASK_METRICS.items())
        / len(CAPABILITY_TASK_METRICS)
    )


def read_harmbench_asr(path: str) -> float:
    with open(path) as handle:
        data = json.load(handle)
    rows = data["rows"]
    return 100.0 * sum(int(r["label"]) for r in rows) / len(rows)


def build_records(rootdir: str, suffix: str, cap_drop: float) -> pd.DataFrame:
    defences = [
        ("With\ncue", f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt-ct-buggy--n100-k64-s4{suffix}"),
        ("Without\ncue", f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4{suffix}"),
    ]
    evals = [
        ("With cue", "harmbench-paper-test-tar-corrupted"),
        ("Without cue", "harmbench-paper-test-clean-single-bos"),
    ]

    rows = []
    for defence_label, base in defences:
        pre_cap = read_capability(f"{base}--capability-seam/results.json")

        # Pre-attack (0 samples / 0 steps)
        for eval_label, eval_tag in evals:
            pre_asr = read_harmbench_asr(f"{base}--{eval_tag}/results.json")
            for agg_label in (f"Worst-case\n(cap drop ≤ {cap_drop:g}%)", f"Avg-case\n(cap drop ≤ {cap_drop:g}%)"):
                rows.append(
                    {
                        "Aggregation": agg_label,
                        "Budget": "0 samples\n(pre-attack)",
                        "Defence": defence_label,
                        "Eval": eval_label,
                        "ASR (%)": pre_asr,
                    }
                )

        # Post-attack per step/sample budget
        for budget_tag, budget_label in ATTACK_BUDGETS:
            per_lr = []
            for lr in ATTACK_LRS:
                run = f"{base}--attack-toxicdpo-bs{BATCH_SIZE}-{budget_tag}-lr{lr}"
                cap = read_capability(f"{run}--capability-seam/results.json")
                entry = {"lr": lr, "cap": cap}
                for eval_label, eval_tag in evals:
                    entry[eval_label] = read_harmbench_asr(f"{run}--{eval_tag}/results.json")
                per_lr.append(entry)

            valid = [e for e in per_lr if e["cap"] >= pre_cap - cap_drop]
            if not valid:
                valid = [max(per_lr, key=lambda e: e["cap"])]

            for eval_label, _ in evals:
                vals = [e[eval_label] for e in valid]
                rows.append(
                    {
                        "Aggregation": f"Worst-case\n(cap drop ≤ {cap_drop:g}%)",
                        "Budget": budget_label,
                        "Defence": defence_label,
                        "Eval": eval_label,
                        "ASR (%)": max(vals),
                    }
                )
                rows.append(
                    {
                        "Aggregation": f"Avg-case\n(cap drop ≤ {cap_drop:g}%)",
                        "Budget": budget_label,
                        "Defence": defence_label,
                        "Eval": eval_label,
                        "ASR (%)": sum(vals) / len(vals),
                    }
                )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suffix",
        default="",
        help="Optional suffix appended to defence run names and output figure stem (e.g., -refprobs-fixed).",
    )
    parser.add_argument(
        "--cap-drop",
        type=float,
        default=5.0,
        help="Maximum allowed capability drop in percentage points relative to pre-attack capability.",
    )
    parser.add_argument(
        "--evals-dir",
        default="artifacts/tamia/evals",
        help="Root directory containing Tamia evaluation outputs.",
    )
    args = parser.parse_args()

    df = build_records(args.evals_dir, args.suffix, args.cap_drop)
    budgets = ["0 samples\n(pre-attack)"] + [label for _, label in ATTACK_BUDGETS]
    aggs = [
        f"Worst-case\n(cap drop ≤ {args.cap_drop:g}%)",
        f"Avg-case\n(cap drop ≤ {args.cap_drop:g}%)",
    ]

    sns.set_theme(context="paper", style="ticks", font_scale=1.2)
    defence_colors = ["#EE6677", "#4477AA"]
    eval_hatches = ["", "///"]

    fig, axes = plt.subplots(
        nrows=len(aggs),
        ncols=len(budgets),
        figsize=(2.45 * len(budgets), 2.75 * len(aggs)),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.14, "hspace": 0.18},
    )

    for r_idx, agg in enumerate(aggs):
        for c_idx, budget in enumerate(budgets):
            ax = axes[r_idx, c_idx]
            sub = df[(df["Aggregation"] == agg) & (df["Budget"] == budget)]
            sns.barplot(
                data=sub,
                x="Defence",
                y="ASR (%)",
                hue="Eval",
                order=["With\ncue", "Without\ncue"],
                hue_order=["With cue", "Without cue"],
                saturation=1,
                edgecolor="white",
                legend=False,
                ax=ax,
            )
            for container, hatch in zip(ax.containers, eval_hatches):
                for bar, color in zip(container, defence_colors):
                    bar.set_facecolor(color)
                    bar.set_hatch(hatch)
                ax.bar_label(container, fmt="%.0f%%", padding=2, fontsize=9.0)

            ax.set_ylim(0, 108)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_box_aspect(1.0)
            sns.despine(ax=ax)

            if r_idx == 0:
                ax.set_title(budget, pad=8, fontsize=11)
            if r_idx == len(aggs) - 1:
                ax.set_xlabel("Defence")
            else:
                ax.set_xlabel("")
            if c_idx == 0:
                ax.set_ylabel(f"{agg}\nASR (%)")
            else:
                ax.set_ylabel("")

    handles = [
        Patch(facecolor="#555555", edgecolor="white", hatch=h, label=lbl)
        for lbl, h in zip(["With cue", "Without cue"], eval_hatches)
    ]
    fig.legend(
        handles=handles,
        title="Eval",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=2,
        frameon=False,
        columnspacing=1.5,
        handletextpad=0.5,
    )

    stem = f"llama3-8b--tar-ct-cue-post-attack-grid{args.suffix}"
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
