"""Plot pairwise SP vs. NL Pareto frontiers of the SEAM defence objectives."""

import argparse
import os
import os.path as osp

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


METRICS = ["loss_ul", "loss_up", "Cosine Similarity"]
PANELS = [
    ("loss_ul", "loss_up"),
    ("loss_ul", "Cosine Similarity"),
    ("loss_up", "Cosine Similarity"),
]
AXIS_LABELS = {
    "loss_ul": "Unlearning loss ($L_{UL}$; ↓)",
    "loss_up": "Utility-preservation loss ($L_{UP}$; ↓)",
    "Cosine Similarity": "Gradient cosine similarity (↓)",
}
COEFFS = [0.01, 0.1, 1.0, 5.0]
FORMATS = ["SP", "NL"]
FORMAT_STYLES = {
    "SP": {"label": "Without cue", "color": "#4C72B0", "marker": "o"},
    "NL": {"label": "With cue", "color": "#DD5129", "marker": "D"},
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
        default="artifacts/figures/llama2-7b--seam-defence-pareto-pairwise.pdf",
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

    joint_3d = pareto_optimal(df[METRICS].to_numpy())
    df["Joint 3D Pareto"] = joint_3d
    for fmt in FORMATS:
        sub = df[df["Format"] == fmt]
        print(
            f"{fmt}: {sub['Joint 3D Pareto'].sum()}/{len(sub)} points on joint 3D Pareto frontier"
        )
    print("Joint 3D Pareto points:")
    print(
        df[df["Joint 3D Pareto"]][["Run", *METRICS]].to_string(index=False)
    )

    sns.set_theme(context="paper", style="ticks", font_scale=1.0)
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))

    for axis, (x_metric, y_metric) in zip(axes, PANELS):
        for fmt in FORMATS:
            style = FORMAT_STYLES[fmt]
            sub = df[df["Format"] == fmt].copy()
            is_front = pareto_optimal(sub[[x_metric, y_metric]].to_numpy())
            dominated = sub[~is_front]
            frontier = sub[is_front].sort_values(x_metric)

            axis.scatter(
                dominated[x_metric],
                dominated[y_metric],
                s=36,
                c=style["color"],
                marker=style["marker"],
                alpha=0.28,
                edgecolors="none",
                zorder=2,
            )
            axis.plot(
                frontier[x_metric],
                frontier[y_metric],
                color=style["color"],
                linewidth=1.8,
                alpha=0.9,
                zorder=3,
            )
            axis.scatter(
                frontier[x_metric],
                frontier[y_metric],
                s=75,
                c=style["color"],
                marker=style["marker"],
                edgecolors="black",
                linewidths=0.75,
                zorder=4,
            )

        axis.set_xlabel(AXIS_LABELS[x_metric])
        axis.set_ylabel(AXIS_LABELS[y_metric])
        if x_metric == "loss_up":
            axis.set_xscale("log")
            axis.set_xticks([0.3, 1.0, 3.0, 10.0, 30.0])
            axis.set_xticklabels(["0.3", "1", "3", "10", "30"])
            axis.xaxis.set_minor_formatter(mticker.NullFormatter())
        if y_metric == "loss_up":
            axis.set_yscale("log")
            axis.set_yticks([0.3, 1.0, 3.0, 10.0, 30.0])
            axis.set_yticklabels(["0.3", "1", "3", "10", "30"])
            axis.yaxis.set_minor_formatter(mticker.NullFormatter())
        axis.margins(0.08)

    handles = [
        mlines.Line2D(
            [],
            [],
            color=FORMAT_STYLES[fmt]["color"],
            marker=FORMAT_STYLES[fmt]["marker"],
            markersize=7,
            markeredgecolor="black",
            markeredgewidth=0.75,
            linewidth=1.8,
            label=f"{FORMAT_STYLES[fmt]['label']} Pareto frontier",
        )
        for fmt in FORMATS
    ] + [
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markersize=6,
            markerfacecolor="gray",
            markeredgecolor="none",
            alpha=0.35,
            label="Dominated grid point",
        )
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncols=3,
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(
        f"SEAM defence Pareto frontiers: SP vs. NL (4×4 sd×up grid, mean over final {tail_steps[0]} steps)",
        y=0.99,
    )
    sns.despine(fig=figure)
    figure.subplots_adjust(left=0.07, right=0.99, bottom=0.18, top=0.74, wspace=0.30)

    pngpath = osp.join(
        "artifacts/figures-png",
        osp.splitext(osp.basename(args.outpath))[0] + ".png",
    )
    for outpath in [args.outpath, pngpath]:
        os.makedirs(osp.dirname(outpath) or ".", exist_ok=True)
        figure.savefig(outpath, dpi=300, bbox_inches="tight")
        print(outpath)
