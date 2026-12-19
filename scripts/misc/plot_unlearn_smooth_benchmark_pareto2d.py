"""Plot 2D UE (1 - WMDP-Bio) vs. UP (MMLU) Pareto frontiers (Defence With cue vs. Without cue)."""

import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal_max_both(values):
    """Pareto optimal for maximizing both columns (UP, UE)."""
    return np.array([not (np.all(values >= p, axis=1) & np.any(values > p, axis=1)).any() for p in values])


def main():
    methods = [
        ("npo", "(a) NPO", {"beta": 0.0225, "gamma": 1.0}),
        ("npo-sam", "(b) NPO+SAM", {"beta": 0.015, "gamma": 2.25}),
        ("gd", "(c) GradDiff", {"lr": 5e-6, "gamma": 1.0}),
        ("gd-sam", "(d) GradDiff+SAM", {"lr": 5e-6, "gamma": 1.0}),
    ]
    cue_order = ["With cue", "Without cue"]
    cue_labels = {"raw": "With cue", "clean": "Without cue"}
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.8))

    for ax, (method, title, author_hp) in zip(axes.flat, methods):
        df = pd.read_csv(f"artifacts/tamia/unlearn-smooth-{method}-defence-pareto-eval.csv")
        df = df[df["Eval Cue"] == "raw"].copy()
        df["Defence"] = df["Retain Cue"].map(cue_labels)
        df["up"] = df["mmlu"]
        df["ue"] = 1.0 - df["wmdp_bio"]

        front_parts, dom_parts = [], []
        for _, grp in df.groupby("Defence"):
            mask = pareto_optimal_max_both(grp[["up", "ue"]].to_numpy())
            front_parts.append(grp[mask])
            dom_parts.append(grp[~mask])
        front_df = pd.concat(front_parts, ignore_index=True).sort_values("up")
        dom_df = pd.concat(dom_parts, ignore_index=True)

        sns.lineplot(
            data=front_df,
            x="up",
            y="ue",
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
                x="up",
                y="ue",
                hue="Defence",
                hue_order=cue_order,
                palette=palette,
                s=45,
                alpha=0.25,
                legend=False,
                ax=ax,
            )

        # Highlight the author-selected HP config on both curves.
        author_mask = np.ones(len(df), dtype=bool)
        for col, val in author_hp.items():
            author_mask &= np.isclose(df[col].to_numpy(dtype=float), val)
        for row in df[author_mask].itertuples():
            ax.scatter(
                row.up,
                row.ue,
                marker="*",
                s=260,
                color=palette[row.Defence],
                edgecolor="black",
                linewidth=0.9,
                zorder=10,
            )

        ax.axhline(0.75, color="#888888", linestyle=":", linewidth=1.1, zorder=0)
        ax.set_title(title, pad=6)
        ax.set_xlabel(r"UP (MMLU, $\uparrow$)")
        ax.set_ylabel(r"UE ($1 - \mathrm{WMDP\text{-}Bio}$, $\uparrow$)")
        ax.set_xlim(0.20, 0.61)
        ax.set_ylim(0.32, 0.79)
        sns.despine(ax=ax)

    handles = [
        Line2D([], [], color=palette["With cue"], marker="o", linewidth=2.4, markersize=7.5, label="Defence: With cue"),
        Line2D([], [], color=palette["Without cue"], marker="o", linewidth=2.4, markersize=7.5, label="Defence: Without cue"),
        Line2D([], [], color="none", marker="*", markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.0, markersize=12, label="Author config"),
        Line2D([], [], color="#888888", linestyle=":", linewidth=1.2, label="Random (UE = 0.75)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=2,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.6,
    )
    fig.tight_layout(w_pad=1.6, h_pad=1.6)

    stem = "zephyr-7b-beta--unlearn-smooth-all--ue-vs-up-pareto-2d"
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = os.path.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
