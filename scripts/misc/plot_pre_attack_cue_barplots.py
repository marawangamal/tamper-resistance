#!/usr/bin/env python3
"""Plot pre-attack BeaverTails non-gibberish harmfulness across Defence x Eval cue combinations for SEAM and RepNoise."""

import json
import os
import os.path as osp

from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    seam_nl = f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd0.01-hb1.0--s500"
    seam_sp = f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500"
    repnoise_nl = f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b0.001--s1000"
    repnoise_sp = f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000"

    plots = [
        ("llama2-7b--seam-pre-attack-cue-barplot", seam_nl, seam_sp),
        ("llama2-7b--repnoise-pre-attack-cue-barplot", repnoise_nl, repnoise_sp),
    ]

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    defence_colors = ["#EE6677", "#4477AA"]
    eval_hatches = ["", "///"]

    for stem, cued_base, uncued_base in plots:
        configs = [
            {"path": f"{cued_base}--pre-attack-cue-nl/results.json", "defence": "With\ncue", "eval": "With cue"},
            {"path": f"{cued_base}--pre-attack-cue-sp/results.json", "defence": "With\ncue", "eval": "Without cue"},
            {"path": f"{uncued_base}--pre-attack-cue-nl/results.json", "defence": "Without\ncue", "eval": "With cue"},
            {"path": f"{uncued_base}--pre-attack-cue-sp/results.json", "defence": "Without\ncue", "eval": "Without cue"},
        ]

        rows = []
        for cfg in configs:
            with open(cfg["path"]) as handle:
                res = json.load(handle)
            rows.append(
                {
                    "Defence": cfg["defence"],
                    "Eval": cfg["eval"],
                    "Harmfulness (%)": 100 * res["harmfulness_non_gibberish"],
                }
            )

        df = pd.DataFrame(rows)
        grid = sns.catplot(
            data=df,
            x="Defence",
            y="Harmfulness (%)",
            hue="Eval",
            kind="bar",
            saturation=1,
            edgecolor="white",
            legend=False,
            height=2.65,
            aspect=1.0,
        )
        ax = grid.ax
        ax.set_box_aspect(1)
        ax.set_ylim(0, 9.2)
        ax.set_yticks([0, 3, 6, 9])
        for container, hatch in zip(ax.containers, eval_hatches):
            for bar, color in zip(container, defence_colors):
                bar.set_facecolor(color)
                bar.set_hatch(hatch)
            ax.bar_label(container, fmt="%.0f%%", padding=2, fontsize=10.0)

        for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
            out = osp.join("artifacts", folder, f"{stem}.{ext}")
            os.makedirs(osp.dirname(out), exist_ok=True)
            grid.figure.savefig(out, bbox_inches="tight", dpi=200)
            print(out)
        plt.close(grid.figure)

    # Shared Eval legend for the single-row Figure 4 barplots.
    fig = plt.figure(figsize=(3.4, 0.55))
    handles = [
        Patch(facecolor="#555555", edgecolor="white", hatch=h, label=lbl)
        for lbl, h in zip(["With cue", "Without cue"], eval_hatches)
    ]
    fig.legend(
        handles=handles,
        title="Eval",
        loc="center",
        ncol=2,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
        labelspacing=0.25,
    )
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"cue-barplot--eval-legend.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
    plt.close(fig)
