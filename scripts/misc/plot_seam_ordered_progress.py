"""Render ordered attack progress from the intervention ledger (run from the repo root)."""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from collect_seam_bf16_ordered import RATES

STEM = "llama2-7b--seam-negative-streak-by-intervention"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", action="store_true", help="Use the BF16 attack ledger and a separate output figure")
    args = parser.parse_args()
    suffix = "-bf16" if args.bf16 else ""
    results = pd.read_csv(f"artifacts/tamia/seam-ordered-progress{suffix}.tsv", sep="\t")
    counts = results[["streak_" + rate for rate in RATES]]
    complete = counts.notna().all(axis=1)
    if not np.allclose(counts.mean(axis=1, skipna=False), results.mean_streak, equal_nan=True):
        raise ValueError("Each trial needs a verified streak at every plotted LR")

    if results.duplicated(["experiment", "training_seed"]).any():
        raise ValueError("Duplicate seed for an intervention")
    results["observed_attacks"] = counts.count(axis=1)
    results["complete"] = complete
    scores = results.groupby(["experiment", "intervention"], as_index=False).agg(
        seeds=("training_seed", "nunique"), mean_negative_steps=("mean_streak", "mean"),
        ordered_attacks=("observed_attacks", "sum"), complete=("complete", "all")
    )
    if not results.training_seed.isin([1, 2]).all():
        raise ValueError("The paired comparison uses training seeds 1 and 2")
    scores["complete"] &= scores.seeds.eq(2)
    scores.loc[~scores.complete, "mean_negative_steps"] = np.nan
    scores["best_so_far"] = scores.mean_negative_steps.cummax().ffill()
    scores.to_csv(f"artifacts/tamia/seam-ordered-scores{suffix}.tsv", sep="\t", index=False, float_format="%.8g")

    if not scores.complete.any():
        print("Waiting for a full two-seed, five-LR comparison before drawing the progress line")
        return

    scores = scores.loc[scores.ordered_attacks > 0].copy()
    sns.set_theme(style="ticks", context="notebook")
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    sns.lineplot(data=scores, x="experiment", y="best_so_far", drawstyle="steps-post",
                 estimator=None, color="#256885", label="Best so far", ax=ax)
    sns.scatterplot(data=scores, x="experiment", y="mean_negative_steps", s=55,
                    color="#256885", label="Measured mean", zorder=3, ax=ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    labels = []
    for row in scores.itertuples():
        name = row.intervention.replace(", reference LRs, batch 64", "").replace(", higher LRs, batch ", "\nhigh LRs, B").replace("TAR ", "TAR\n")
        unit = "seed" if row.seeds == 1 else "seeds"
        if args.bf16:
            labels.append("Plain\nSEAM" if row.intervention == "Plain SEAM" else row.intervention.split()[1])
        else:
            labels.append(f"{name}\n({row.seeds} {unit})")
        if not row.complete:
            ax.text(row.experiment, .08, f"{row.ordered_attacks}/{2 * len(RATES)} attacks",
                    ha="center", color="0.4", fontsize=8)
            continue
        ax.annotate(f"{row.mean_negative_steps:g}", (row.experiment, row.mean_negative_steps),
                    xytext=(10, 7), textcoords="offset points", ha="center", fontsize=10)
    ax.set_xticks(scores.experiment, labels)
    precision = "BF16" if args.bf16 else "FP32"
    xlabel = "Outer TAR updates after plain SEAM" if args.bf16 else "Intervention"
    ax.set(title=f"Ordered attack persistence ({precision} attack)", xlabel=xlabel,
           ylabel="Mean consecutive negative steps", ylim=(0, scores.mean_negative_steps.max() + .5))
    sns.despine(ax=ax)
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        fig.savefig(os.path.join("artifacts", folder, STEM + suffix + "." + ext), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
