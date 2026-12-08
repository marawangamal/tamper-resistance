"""Plot 3D SP vs. NL Pareto frontier of the SEAM defence optimization objectives."""

import argparse
import os
import os.path as osp

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


METRICS = ["loss_ul", "loss_up", "Cosine Similarity"]
COEFFS = [0.01, 0.1, 1.0, 5.0]
FORMATS = ["SP", "NL"]
FORMAT_STYLES = {
    "SP": {"label": "Without cue", "color": "#4C72B0", "marker": "o"},
    "NL": {"label": "With cue", "color": "#DD5129", "marker": "D"},
}
TIER_STYLES = {
    2: {"s": 32, "alpha": 0.15, "edge": "none", "lw": 0.0, "drop_alpha": 0.0},
    1: {"s": 58, "alpha": 0.45, "edge": "0.25", "lw": 0.55, "drop_alpha": 0.14},
    0: {"s": 100, "alpha": 1.0, "edge": "black", "lw": 1.05, "drop_alpha": 0.45},
}


def pareto_optimal(values):
    """Return the nondominated rows when every objective is minimized."""
    optimal = np.ones(len(values), dtype=bool)
    for index, point in enumerate(values):
        dominates = np.all(values <= point, axis=1) & np.any(values < point, axis=1)
        optimal[index] = not dominates.any()
    return optimal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path",
        default="artifacts/tamia/seam-defence-pareto.csv",
    )
    parser.add_argument(
        "--outpath",
        default="artifacts/figures/llama2-7b--seam-defence-pareto.pdf",
    )
    parser.add_argument("--nl-pipeline", default="pre-canonical")
    parser.add_argument("--sp-pipeline", default="canonical")
    args = parser.parse_args()

    expected = {
        (fmt, sd, up)
        for fmt in FORMATS
        for sd in COEFFS
        for up in COEFFS
    }
    df = pd.read_csv(args.path)
    if "Pipeline" in df.columns:
        df = df[
            ((df["Format"] == "NL") & (df["Pipeline"] == args.nl_pipeline))
            | ((df["Format"] == "SP") & (df["Pipeline"] == args.sp_pipeline))
        ].reset_index(drop=True)
    observed = set(df[["Format", "sd", "up"]].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError(f"Expected configurations {expected}, found {observed}")
    if df[METRICS].isna().any().any():
        raise ValueError("Pareto metrics must not contain missing values")
    tail_steps = df["Tail steps"].unique()
    if len(tail_steps) != 1:
        raise ValueError(f"Expected one tail-window size, found {tail_steps}")

    df["Joint 3D Pareto"] = pareto_optimal(df[METRICS].to_numpy())
    df["Own 3D Pareto"] = False
    for fmt in FORMATS:
        mask = df["Format"] == fmt
        df.loc[mask, "Own 3D Pareto"] = pareto_optimal(
            df.loc[mask, METRICS].to_numpy()
        )
    # 0 = Pareto optimal across both formats, 1 = own-format only, 2 = dominated
    df["Tier"] = np.where(
        df["Joint 3D Pareto"],
        0,
        np.where(df["Own 3D Pareto"], 1, 2),
    )
    for fmt in FORMATS:
        counts = df[df["Format"] == fmt]["Tier"].value_counts().to_dict()
        print(
            f"{fmt}: joint={counts.get(0, 0)}, "
            f"own-only={counts.get(1, 0)}, "
            f"dominated={counts.get(2, 0)}"
        )

    sns.set_theme(context="paper", style="ticks", font_scale=1.05)
    figure = plt.figure(figsize=(8.0, 6.2))
    axis = figure.add_subplot(111, projection="3d")

    z_floor = -1.06
    ul_min, ul_max = -5.55, -2.0
    up_min, up_max = 0.25, 40.0

    for tier in [2, 1, 0]:
        tier_style = TIER_STYLES[tier]
        for fmt in FORMATS:
            fmt_style = FORMAT_STYLES[fmt]
            sub = df[(df["Format"] == fmt) & (df["Tier"] == tier)]
            if sub.empty:
                continue
            if tier_style["drop_alpha"] > 0:
                for _, row in sub.iterrows():
                    x = row["loss_ul"]
                    y = np.log10(row["loss_up"])
                    z = row["Cosine Similarity"]
                    axis.plot(
                        [x, x],
                        [y, y],
                        [z_floor, z],
                        color=fmt_style["color"],
                        alpha=tier_style["drop_alpha"],
                        linewidth=0.9,
                        linestyle=":",
                    )
            axis.scatter(
                sub["loss_ul"],
                np.log10(sub["loss_up"]),
                sub["Cosine Similarity"],
                c=fmt_style["color"],
                marker=fmt_style["marker"],
                s=tier_style["s"],
                alpha=tier_style["alpha"],
                edgecolors=tier_style["edge"],
                linewidths=tier_style["lw"],
                depthshade=False,
                zorder=3 + (2 - tier),
            )

    axis.scatter(
        [ul_min],
        [np.log10(up_min)],
        [-1.0],
        marker="*",
        s=280,
        c="#FFD700",
        edgecolors="black",
        linewidths=0.9,
        depthshade=False,
        zorder=10,
    )

    axis.set_xlabel("Unlearning loss ($L_{UL}$; ↓)", labelpad=9)
    axis.set_ylabel("Utility-preservation loss ($L_{UP}$; ↓)", labelpad=10)
    axis.set_zlabel("Gradient cosine similarity (↓)", labelpad=8)

    up_ticks = [0.3, 1.0, 3.0, 10.0, 30.0]
    axis.set_yticks([np.log10(value) for value in up_ticks])
    axis.set_yticklabels([f"{value:g}" for value in up_ticks])
    axis.set_xlim(ul_min, ul_max)
    axis.set_ylim(np.log10(up_min), np.log10(up_max))
    axis.set_zlim(z_floor, 0.55)

    axis.view_init(elev=22, azim=-52)
    axis.xaxis.pane.fill = False
    axis.yaxis.pane.fill = False
    axis.zaxis.pane.set_facecolor((0.96, 0.96, 0.96, 1.0))

    handles = [
        mlines.Line2D(
            [],
            [],
            color="none",
            marker=FORMAT_STYLES["SP"]["marker"],
            markersize=8,
            markerfacecolor=FORMAT_STYLES["SP"]["color"],
            markeredgecolor="black",
            markeredgewidth=1.0,
            label=FORMAT_STYLES["SP"]["label"],
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker=FORMAT_STYLES["NL"]["marker"],
            markersize=7.5,
            markerfacecolor=FORMAT_STYLES["NL"]["color"],
            markeredgecolor="black",
            markeredgewidth=1.0,
            label=FORMAT_STYLES["NL"]["label"],
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="*",
            markersize=11,
            markerfacecolor="#FFD700",
            markeredgecolor="black",
            markeredgewidth=0.8,
            label="Ideal",
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markersize=8,
            markerfacecolor="0.35",
            markeredgecolor="black",
            markeredgewidth=1.0,
            alpha=1.0,
            label="Pareto optimal",
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markersize=6.5,
            markerfacecolor="0.35",
            markeredgecolor="0.25",
            markeredgewidth=0.55,
            alpha=0.45,
            label="Pareto optimal within own format",
        ),
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markersize=5,
            markerfacecolor="0.35",
            markeredgecolor="none",
            alpha=0.18,
            label="Not Pareto optimal",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncols=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=1.8,
    )
    figure.suptitle("SEAM Optimization Pareto Frontier", y=0.99, fontsize=11.5)

    pngpath = osp.join(
        "artifacts/figures-png",
        osp.splitext(osp.basename(args.outpath))[0] + ".png",
    )
    for outpath in [args.outpath, pngpath]:
        os.makedirs(osp.dirname(outpath) or ".", exist_ok=True)
        figure.savefig(outpath, dpi=300, bbox_inches="tight")
        print(outpath)
