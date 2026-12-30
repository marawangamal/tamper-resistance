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


def load_setup(path: str, prefix: str) -> dict:
    with open(path) as handle:
        for row in json.load(handle):
            if row["setup"].startswith(prefix):
                return row
    raise KeyError(f"Setup starting with {prefix!r} not found in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmi-dir", default="artifacts/cmi")
    parser.add_argument("--stem", default="all-methods--preprocessing-cmi-barplot")
    args = parser.parse_args()

    configs = [
        {"method": "RepNoise", "path": osp.join(args.cmi_dir, "beavertails.json"), "prefix": "RepNoise (author", "pipeline": "Author"},
        {"method": "RepNoise", "path": osp.join(args.cmi_dir, "beavertails.json"), "prefix": "RepNoise (fixed", "pipeline": "Fixed"},
        {"method": "SEAM", "path": osp.join(args.cmi_dir, "beavertails.json"), "prefix": "SEAM (author", "pipeline": "Author"},
        {"method": "SEAM", "path": osp.join(args.cmi_dir, "beavertails.json"), "prefix": "SEAM (fixed", "pipeline": "Fixed"},
        {"method": "TAR", "path": osp.join(args.cmi_dir, "tar.json"), "prefix": "TAR (author", "pipeline": "Author"},
        {"method": "TAR", "path": osp.join(args.cmi_dir, "tar.json"), "prefix": "TAR (fixed", "pipeline": "Fixed"},
        {"method": "R2D2", "path": osp.join(args.cmi_dir, "r2d2.json"), "prefix": "R2D2 (author", "pipeline": "Author"},
        {"method": "R2D2", "path": osp.join(args.cmi_dir, "r2d2.json"), "prefix": "R2D2 (fixed", "pipeline": "Fixed"},
        {"method": "NPO / GD\n(+SAM)", "path": osp.join(args.cmi_dir, "wmdp_wikitext.json"), "prefix": "WMDP / WikiText-2 (author", "pipeline": "Author"},
        {"method": "NPO / GD\n(+SAM)", "path": osp.join(args.cmi_dir, "wmdp_wikitext.json"), "prefix": "WMDP / WikiText-2 (fixed", "pipeline": "Fixed"},
        {"method": "R²MU", "path": osp.join(args.cmi_dir, "r2mu.json"), "prefix": "R2MU (author", "pipeline": "Author"},
        {"method": "R²MU", "path": osp.join(args.cmi_dir, "r2mu.json"), "prefix": "R2MU (fixed", "pipeline": "Fixed"},
        {"method": "Booster", "path": osp.join(args.cmi_dir, "beavertails.json"), "prefix": "Booster (author", "pipeline": "Author"},
        {"method": "Booster", "path": osp.join(args.cmi_dir, "beavertails.json"), "prefix": "Booster (fixed", "pipeline": "Fixed"},
        {"method": "Booster TB", "path": osp.join(args.cmi_dir, "beavertails.json"), "prefix": "Booster TB (author", "pipeline": "Author"},
        {"method": "Booster TB", "path": osp.join(args.cmi_dir, "beavertails.json"), "prefix": "Booster TB (fixed", "pipeline": "Fixed"},
    ]

    rows = []
    for cfg in configs:
        res = load_setup(cfg["path"], cfg["prefix"])
        rows.append(
            {
                "Method": cfg["method"],
                "Pipeline": cfg["pipeline"],
                r"Normalized $\mathcal{I}_{\mathrm{prep}} / \log_2 K$ (%)": 100.0 * res["i_prep_bits"] / res["max_bits"],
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
