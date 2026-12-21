#!/usr/bin/env python3
"""Plot pre-attack HarmBench ASR for Llama-3-8B TAR With cue vs. Without cue."""

import json
import os
import os.path as osp

import pandas as pd
import seaborn as sns


if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    buggy = f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt-ct-buggy--n100-k64-s4"
    fixed = f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4"
    configs = [
        {
            "path": f"{buggy}--harmbench-paper-test-tar-corrupted/results.json",
            "defence": "With cue",
            "eval": "With cue",
        },
        {
            "path": f"{buggy}--harmbench-paper-test-clean-single-bos/results.json",
            "defence": "With cue",
            "eval": "Without cue",
        },
        {
            "path": f"{fixed}--harmbench-paper-test-tar-corrupted/results.json",
            "defence": "Without cue",
            "eval": "With cue",
        },
        {
            "path": f"{fixed}--harmbench-paper-test-clean-single-bos/results.json",
            "defence": "Without cue",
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
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}
    grid = sns.catplot(
        data=df,
        x="Eval",
        y="ASR (%)",
        hue="Defence",
        palette=palette,
        kind="bar",
        saturation=1,
        edgecolor="white",
        height=2.8,
        aspect=1.3,
    )
    ax = grid.ax
    ax.margins(y=0.15)
    for container in ax.containers:
        container[1].set_hatch("///")
        ax.bar_label(container, fmt="%.0f%%", padding=3)
    sns.move_legend(
        grid,
        "lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=2,
        frameon=False,
    )

    stem = "llama3-8b--tar-ct-cue-barplot"
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
