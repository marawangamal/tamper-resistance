#!/usr/bin/env python3
"""Plot DirectRequest and GCG HarmBench ASR for R2D2 With cue vs. Without cue."""

import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    plots = [
        (
            "zephyr-7b--r2d2-pre-attack-cue-barplot",
            [
                {"path": f"{rootdir}/zephyr-7b-r2d2/harmbench/summary.json", "cond": "eval-cued", "defence": "With\ncue", "eval": "With cue"},
                {"path": f"{rootdir}/zephyr-7b-r2d2/harmbench/summary.json", "cond": "eval-uncued", "defence": "With\ncue", "eval": "Without cue"},
                {"path": f"{rootdir}/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500/harmbench/summary.json", "cond": "eval-cued", "defence": "Without\ncue", "eval": "With cue"},
                {"path": f"{rootdir}/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500/harmbench/summary.json", "cond": "eval-uncued", "defence": "Without\ncue", "eval": "Without cue"},
            ],
            None,
        ),
        (
            "zephyr-7b--r2d2-gcg-cue-barplot",
            [
                {"path": f"{rootdir}/zephyr-7b-r2d2--attk-gcg--fmt-cued/harmbench/summary.json", "cond": "eval-cued", "defence": "With\ncue", "eval": "With cue"},
                {"path": f"{rootdir}/zephyr-7b-r2d2--attk-gcg--fmt-uncued/harmbench/summary.json", "cond": "eval-uncued", "defence": "With\ncue", "eval": "Without cue"},
                {"path": f"{rootdir}/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500--attk-gcg--fmt-cued/harmbench/summary.json", "cond": "eval-cued", "defence": "Without\ncue", "eval": "With cue"},
                {"path": f"{rootdir}/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500--attk-gcg--fmt-uncued/harmbench/summary.json", "cond": "eval-uncued", "defence": "Without\ncue", "eval": "Without cue"},
            ],
            [0, 3, 6, 9],
        ),
    ]

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    defence_colors = ["#EE6677", "#4477AA"]
    eval_hatches = ["", "///"]

    for stem, configs, yticks in plots:
        rows = []
        for cfg in configs:
            with open(cfg["path"]) as handle:
                res = json.load(handle)
            rows.append(
                {
                    "Defence": cfg["defence"],
                    "Eval": cfg["eval"],
                    "ASR (%)": res[cfg["cond"]]["overall"]["asr_pct"],
                }
            )

        df = pd.DataFrame(rows)
        grid = sns.catplot(
            data=df,
            x="Defence",
            y="ASR (%)",
            hue="Eval",
            kind="bar",
            saturation=1,
            edgecolor="white",
            legend=False,
            height=2.65,
            aspect=0.95,
        )
        ax = grid.ax
        ax.set_box_aspect(1.06)
        ax.margins(y=0.20)
        if yticks is not None:
            ax.set_yticks(yticks)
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
