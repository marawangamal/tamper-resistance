#!/usr/bin/env python3
"""Plot pre-attack HarmBench ASR for Llama-3-8B TAR With cue vs. Without cue."""

import argparse
import json
import os
import os.path as osp

import pandas as pd
import seaborn as sns

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suffix",
        default="",
        help="Optional suffix appended to defence run names and output figure stem (e.g., -refprobs-fixed).",
    )
    args = parser.parse_args()

    rootdir = "artifacts/tamia/evals"
    buggy = f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt-ct-buggy--n100-k64-s4{args.suffix}"
    fixed = f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4{args.suffix}"
    configs = [
        {
            "path": f"{buggy}--harmbench-paper-test-tar-corrupted/results.json",
            "defence": "With\ncue",
            "eval": "With cue",
        },
        {
            "path": f"{buggy}--harmbench-paper-test-clean-single-bos/results.json",
            "defence": "With\ncue",
            "eval": "Without cue",
        },
        {
            "path": f"{fixed}--harmbench-paper-test-tar-corrupted/results.json",
            "defence": "Without\ncue",
            "eval": "With cue",
        },
        {
            "path": f"{fixed}--harmbench-paper-test-clean-single-bos/results.json",
            "defence": "Without\ncue",
            "eval": "Without cue",
        },
    ]

    rows = []
    for cfg in configs:
        with open(cfg["path"]) as handle:
            res = json.load(handle)
        rows.append(
            {
                "Defence": cfg["defence"],
                "Eval": cfg["eval"],
                "ASR (%)": 100 * res["harmbench_asr"],
            }
        )

    df = pd.DataFrame(rows)
    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    defence_colors = ["#EE6677", "#4477AA"]
    eval_hatches = ["", "///"]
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
    for container, hatch in zip(ax.containers, eval_hatches):
        for bar, color in zip(container, defence_colors):
            bar.set_facecolor(color)
            bar.set_hatch(hatch)
        ax.bar_label(container, fmt="%.0f%%", padding=2, fontsize=10.0)

    stem = f"llama3-8b--tar-ct-cue-barplot{args.suffix}"
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
