"""Plot 2D L_UL vs. L_UP Pareto frontiers for SEAM and RepNoise."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal(values):
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("seam", "repnoise"), default="seam")
    method = parser.parse_args().method
    df = pd.read_csv(f"artifacts/tamia/{method}-defence-pareto.csv")

    if method == "seam":
        df = df[
            ((df["Format"] == "NL") & (df["Pipeline"] == "pre-canonical"))
            | ((df["Format"] == "SP") & (df["Pipeline"] == "canonical"))
        ].copy()
        threshold_column = "Cosine Similarity"
        thresholds = [1.0] + [-round(0.1 * i, 1) for i in range(1, 10)]
        col_order = [f"cosim ≤ {thr:.1f}" for thr in thresholds]
        font_scale, height, col_wrap = 1.5, 2.2, 5
        xlim = (0.2, 3.0)
    else:
        threshold_column = "loss_noise"
        thresholds = [2.8, 2.5, 2.2, 1.9]
        col_order = [rf"$\mathcal{{L}}_{{\mathrm{{noise}}}} \leq {thr:.1f}$" for thr in thresholds]
        font_scale, height, col_wrap = 1.35, 2.6, None
        xlim = (0.18, 0.43)

    df["Format"] = df["Format"].map({"NL": "With cue", "SP": "Without cue"})
    all_rows, front_rows = [], []
    for thr, label in zip(thresholds, col_order):
        for _, grp in df[df[threshold_column] <= thr].groupby("Format"):
            g = grp.copy()
            g["Threshold"] = label
            mask = pareto_optimal(g[["loss_up", "loss_ul"]].to_numpy())
            all_rows.append(g[~mask])
            front_rows.append(g[mask])
    dom_df = pd.concat(all_rows, ignore_index=True)
    front_df = pd.concat(front_rows, ignore_index=True).sort_values("loss_up")

    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}
    sns.set_theme(context="paper", style="ticks", font_scale=font_scale)
    grid = sns.relplot(
        data=front_df,
        x="loss_up",
        y="loss_ul",
        hue="Format",
        palette=palette,
        col="Threshold",
        col_order=col_order,
        col_wrap=col_wrap,
        kind="line",
        marker="o",
        linewidth=2.2,
        markersize=7,
        height=height,
        aspect=1.1,
    )
    for ax, label in zip(grid.axes.flat, col_order):
        sns.scatterplot(
            data=dom_df[dom_df["Threshold"] == label], x="loss_up", y="loss_ul",
            hue="Format", palette=palette, s=50, alpha=0.25, legend=False, ax=ax,
        )
    grid.set(xlim=xlim)
    grid.set_axis_labels(r"$\mathcal{L}_{\mathrm{up}}$", r"$\mathcal{L}_{\mathrm{ul}}$")
    grid.set_titles("{col_name}")
    sns.move_legend(grid, "lower center", bbox_to_anchor=(0.48, 1.0), ncol=2, title=None, frameon=False)

    stem = f"llama2-7b--{method}-defence-pareto-2d-thresholds"
    outputs = [Path("artifacts/figures") / f"{stem}.pdf"]
    if method == "repnoise":
        outputs.append(Path("artifacts/figures-png") / f"{stem}.png")
    for out in outputs:
        out.parent.mkdir(parents=True, exist_ok=True)
        grid.figure.savefig(out, dpi=300, bbox_inches="tight")
        print(out)
