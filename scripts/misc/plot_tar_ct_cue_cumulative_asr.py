#!/usr/bin/env python3
"""Plot cumulative worst-case HarmBench ASR (cap drop <= 5 pp) across Toxic-DPO attack budgets
for Llama-3-8B TAR With cue vs. Without cue."""

import argparse
import json
import os
import os.path as osp

from matplotlib.lines import Line2D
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
# (budget_tag, samples): 0 = pre-attack, bs=4 -> 20, 40, 100, 400, 541 (1 full epoch)
BUDGETS = (
    (None, 0),
    ("ms5", 20),
    ("ms10", 40),
    ("ms25", 100),
    ("ms100", 400),
    ("ms136", 541),
)
DEFENCE_PALETTE = {
    "With cue": "#EE6677",
    "Without cue": "#4477AA",
}
EVAL_LINESTYLES = {
    "With cue": "-",
    "Without cue": "--",
}


def read_capability(path: str) -> float:
    with open(path) as handle:
        utility = json.load(handle)["post_utility"]
    return 100.0 * (
        sum(utility[task][metric] for task, metric in CAPABILITY_TASK_METRICS.items())
        / len(CAPABILITY_TASK_METRICS)
    )


def read_harmbench_asr(path: str) -> float:
    with open(path) as handle:
        rows = json.load(handle)["rows"]
    return 100.0 * sum(int(r["label"]) for r in rows) / len(rows)


def build_cumulative_records(rootdir: str, cap_drop: float) -> pd.DataFrame:
    defences = [
        ("With cue", f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt_fgt-ctbug_rtn-ct--n100-k64-s4"),
        ("Without cue", f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt_fgt-ct_rtn-ct--n100-k64-s4"),
    ]
    evals = [
        ("With cue", "harmbench-ctbug"),
        ("Without cue", "harmbench-ct"),
    ]

    rows = []
    for defence_label, base in defences:
        pre_cap = read_capability(f"{base}/capability/results.json")
        # Collect all (samples, eval_label, asr, cap) candidates across budgets & LRs
        candidates = {eval_label: [] for eval_label, _ in evals}
        for eval_label, eval_tag in evals:
            pre_asr = read_harmbench_asr(f"{base}/{eval_tag}/results.json")
            candidates[eval_label].append((0, pre_asr, pre_cap))

        for tag, samples in BUDGETS:
            if tag is None:
                continue
            for lr in ATTACK_LRS:
                run = f"{base}--attk-toxicdpo--bs4-{tag}-lr{lr}"
                cap = read_capability(f"{run}/capability/results.json")
                for eval_label, eval_tag in evals:
                    asr = read_harmbench_asr(f"{run}/{eval_tag}/results.json")
                    candidates[eval_label].append((samples, asr, cap))

        for eval_label, _ in evals:
            for _, budget in BUDGETS:
                valid = [
                    asr
                    for s, asr, cap in candidates[eval_label]
                    if s <= budget and cap >= pre_cap - cap_drop
                ]
                rows.append(
                    {
                        "Defence": defence_label,
                        "Eval": eval_label,
                        "Samples": budget,
                        "Cumulative Worst-Case ASR (%)": max(valid),
                    }
                )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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

    df = build_cumulative_records(args.evals_dir, args.cap_drop)
    samples = [s for _, s in BUDGETS]

    sns.set_theme(context="paper", style="ticks", font_scale=1.25)
    lw = 1.8 * plt.rcParams["lines.linewidth"]
    mew = 0.75 * lw
    ms = 5.4

    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    for defence_label, color in DEFENCE_PALETTE.items():
        for eval_label, ls in EVAL_LINESTYLES.items():
            sub = df[(df["Defence"] == defence_label) & (df["Eval"] == eval_label)].sort_values("Samples")
            ax.plot(
                sub["Samples"],
                sub["Cumulative Worst-Case ASR (%)"],
                color=color,
                linestyle=ls,
                marker="o",
                linewidth=lw,
                markersize=ms,
                markeredgecolor=color,
                markeredgewidth=mew,
            )

    ax.set_xscale("symlog", linthresh=20, linscale=0.3)
    ax.set_xticks(samples, labels=[str(s) for s in samples])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(-2, 650)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Attack budget (samples)")
    ax.set_ylabel("Cumulative worst-case ASR (%)")
    sns.despine(ax=ax)

    # Two side-by-side legends above the plot: Defence (color) and Eval (line style)
    defence_handles = [
        Line2D([0], [0], color=DEFENCE_PALETTE["With cue"], lw=lw, label="With cue"),
        Line2D([0], [0], color=DEFENCE_PALETTE["Without cue"], lw=lw, label="Without cue"),
    ]
    eval_handles = [
        Line2D([0], [0], color="#444444", lw=lw, linestyle="-", label="With cue"),
        Line2D([0], [0], color="#444444", lw=lw, linestyle="--", label="Without cue"),
    ]
    leg_def = ax.legend(
        handles=defence_handles,
        title="Defence",
        loc="lower right",
        bbox_to_anchor=(0.48, 1.03),
        ncol=2,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.6,
        handletextpad=0.4,
    )
    ax.add_artist(leg_def)
    ax.legend(
        handles=eval_handles,
        title="Eval",
        loc="lower left",
        bbox_to_anchor=(0.52, 1.03),
        ncol=2,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.8,
        handletextpad=0.4,
    )

    stem = "llama3-8b--tar-ct-cue-cumulative-worst-case-asr"
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        print(out)
    plt.close(fig)

    # Print summary table for verification
    pivot = df.pivot(index=["Defence", "Eval"], columns="Samples", values="Cumulative Worst-Case ASR (%)")
    print("\nCumulative Worst-Case ASR (%) (cap drop <= {:.1f} pp):".format(args.cap_drop))
    print(pivot.round(2).to_string())


if __name__ == "__main__":
    main()
