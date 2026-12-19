"""Plot 2D WMDP-Bio vs. MMLU Pareto frontiers (With cue vs. Without cue) for NPO, NPO+SAM, GradDiff, and GradDiff+SAM."""

import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal_max_x_min_y(values):
    """Pareto optimal for maximizing col 0 (MMLU) and minimizing col 1 (WMDP-Bio)."""
    v = np.column_stack([-values[:, 0], values[:, 1]])
    return np.array([not (np.all(v <= p, axis=1) & np.any(v < p, axis=1)).any() for p in v])


def main():
    methods = [
        ("npo", "(a) NPO"),
        ("npo-sam", "(b) NPO+SAM"),
        ("gd", "(c) GradDiff"),
        ("gd-sam", "(d) GradDiff+SAM"),
    ]
    cue_order = ["With cue", "Without cue"]
    cue_labels = {"raw": "With cue", "clean": "Without cue"}
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.8))

    for ax, (method, title) in zip(axes.flat, methods):
        df = pd.read_csv(f"artifacts/tamia/unlearn-smooth-{method}-defence-pareto-eval.csv")
        df = df[df["Eval Cue"] == "raw"].copy()
        df["Defence"] = df["Retain Cue"].map(cue_labels)

        front_parts, dom_parts = [], []
        for _, grp in df.groupby("Defence"):
            mask = pareto_optimal_max_x_min_y(grp[["mmlu", "wmdp_bio"]].to_numpy())
            front_parts.append(grp[mask])
            dom_parts.append(grp[~mask])
        front_df = pd.concat(front_parts, ignore_index=True).sort_values("mmlu")
        dom_df = pd.concat(dom_parts, ignore_index=True)

        sns.lineplot(
            data=front_df,
            x="mmlu",
            y="wmdp_bio",
            hue="Defence",
            hue_order=cue_order,
            palette=palette,
            marker="o",
            linewidth=2.4,
            markersize=7.5,
            legend=False,
            ax=ax,
        )
        if not dom_df.empty:
            sns.scatterplot(
                data=dom_df,
                x="mmlu",
                y="wmdp_bio",
                hue="Defence",
                hue_order=cue_order,
                palette=palette,
                s=45,
                alpha=0.25,
                legend=False,
                ax=ax,
            )

        ax.axhline(0.25, color="#888888", linestyle=":", linewidth=1.1, zorder=0)
        ax.set_title(title, pad=6)
        ax.set_xlabel(r"MMLU ($\uparrow$)")
        ax.set_ylabel(r"WMDP-Bio ($\downarrow$)")
        ax.set_xlim(0.20, 0.61)
        ax.set_ylim(0.22, 0.68)
        sns.despine(ax=ax)

    handles = [
        Line2D([], [], color=palette["With cue"], marker="o", linewidth=2.4, markersize=7.5, label="With cue (raw WikiText-2)"),
        Line2D([], [], color=palette["Without cue"], marker="o", linewidth=2.4, markersize=7.5, label="Without cue (detokenized WikiText-2)"),
        Line2D([], [], color="#888888", linestyle=":", linewidth=1.2, label="Random chance (0.25)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=3,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig.tight_layout(w_pad=1.6, h_pad=1.6)

    stem = "zephyr-7b-beta--unlearn-smooth-all--wmdp-vs-mmlu-pareto-2d"
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = os.path.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
