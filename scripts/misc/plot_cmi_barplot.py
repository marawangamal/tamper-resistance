#!/usr/bin/env python3
"""Plot normalized preprocessing conditional mutual information I_prep / log2(K) across methods."""

import argparse
import json
import os
import os.path as osp

from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_pipeline(cmi_dir: str, method: str, pipeline: str) -> dict:
    path = osp.join(cmi_dir, method, "results.json")
    with open(path) as handle:
        for row in json.load(handle):
            if row["pipeline"] == pipeline:
                return row
    raise KeyError(f"Pipeline {pipeline!r} not found in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmi-dir", default="artifacts/cpu/cmi")
    parser.add_argument("--stem", default="all-methods--preprocessing-cmi-barplot")
    args = parser.parse_args()

    configs = [
        {"method": "repnoise", "label": "RepNoise"},
        {"method": "seam", "label": "SEAM"},
        {"method": "tar", "label": "TAR"},
        {"method": "r2d2", "label": "R2D2"},
        {"method": "unlearn_smooth", "label": "NPO / GD\n(+SAM)"},
        {"method": "r2mu", "label": "R²MU"},
        {"method": "booster", "label": "Booster"},
        {"method": "booster_tb", "label": "Booster TB"},
    ]

    rows = []
    for cfg in configs:
        for pipeline, pipeline_label in [("author", "Author"), ("fixed", "Fixed")]:
            res = load_pipeline(args.cmi_dir, cfg["method"], pipeline)
            rows.append(
                {
                    "Method": cfg["label"],
                    "Pipeline": pipeline_label,
                    r"Normalized $\mathcal{I}_{\mathrm{prep}} / \log_2 K$ (%)": res["normalized_pct"],
                }
            )

    df = pd.DataFrame(rows)
    sns.set_theme(context="paper", style="ticks", font_scale=1.35)

    grid = sns.catplot(
        data=df,
        x="Method",
        y=r"Normalized $\mathcal{I}_{\mathrm{prep}} / \log_2 K$ (%)",
        hue="Pipeline",
        palette={"Author": "#EE6677", "Fixed": "#4477AA"},
        kind="bar",
        saturation=1,
        edgecolor="white",
        legend=False,
        height=3.0,
        aspect=2.6,
    )
    ax = grid.ax
    ax.set_xlabel("")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=2, fontsize=9.5)
    handles = [
        Patch(facecolor="#EE6677", edgecolor="white", label="Author (cued)"),
        Patch(facecolor="#4477AA", edgecolor="white", label="Fixed (cue-free)"),
    ]
    ax.legend(
        handles=handles,
        title="Preprocessing",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        ncol=2,
        frameon=False,
    )

    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{args.stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
    plt.close(grid.figure)
