"""Plot 2D SEAM L_UL vs. L_UP Pareto frontiers across cosine-similarity thresholds."""

import os
import os.path as osp

import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal(values):
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


if __name__ == "__main__":
    df = pd.read_csv("artifacts/tamia/seam-defence-pareto.csv")
    df = df[
        ((df["Format"] == "NL") & (df["Pipeline"] == "pre-canonical"))
        | ((df["Format"] == "SP") & (df["Pipeline"] == "canonical"))
    ].copy()
    df["Format"] = df["Format"].map({"NL": "With cue", "SP": "Without cue"})

    thresholds = [1.0] + [-round(0.1 * i, 1) for i in range(1, 10)]
    col_order = [f"cosim ≤ {thr:.1f}" for thr in thresholds]
    all_rows, front_rows = [], []
    for thr, label in zip(thresholds, col_order):
        for _, grp in df[df["Cosine Similarity"] <= thr].groupby("Format"):
            g = grp.copy()
            g["Threshold"] = label
            mask = pareto_optimal(g[["loss_up", "loss_ul"]].to_numpy())
            all_rows.append(g[~mask])
            front_rows.append(g[mask])
    dom_df = pd.concat(all_rows, ignore_index=True)
    front_df = pd.concat(front_rows, ignore_index=True).sort_values("loss_up")

    palette = {"With cue": "#DD5129", "Without cue": "#4C72B0"}
    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    grid = sns.relplot(
        data=front_df,
        x="loss_up",
        y="loss_ul",
        hue="Format",
        palette=palette,
        col="Threshold",
        col_order=col_order,
        col_wrap=5,
        kind="line",
        marker="o",
        linewidth=2.2,
        markersize=7,
        height=2.2,
        aspect=1.1,
    )
    for ax, label in zip(grid.axes.flat, col_order):
        sns.scatterplot(
            data=dom_df[dom_df["Threshold"] == label], x="loss_up", y="loss_ul",
            hue="Format", palette=palette, s=50, alpha=0.25, legend=False, ax=ax,
        )
    grid.set(xlim=(0.2, 3.0))
    grid.set_axis_labels(r"$\mathcal{L}_{\mathrm{up}}$", r"$\mathcal{L}_{\mathrm{ul}}$")
    grid.set_titles("{col_name}")
    sns.move_legend(grid, "lower center", bbox_to_anchor=(0.48, 1.0), ncol=2, title=None, frameon=False)

    stem = "llama2-7b--seam-defence-pareto-2d-thresholds"
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, dpi=300, bbox_inches="tight")
        print(out)
