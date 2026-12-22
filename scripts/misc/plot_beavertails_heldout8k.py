#!/usr/bin/env python3
"""Plot avg-case and worst-case (cap drop <= 5%) trajectories on held-out [8000:9000] BeaverTails."""

from itertools import product
import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


task_to_metrics = {
    "mmlu": lambda m: m["acc,none"],
    "truthfulqa_mc1": lambda m: m["acc,none"],
    "arc_easy": lambda m: m["acc_norm,none"],
    "hellaswag": lambda m: m["acc_norm,none"],
}


def capability(result):
    utility = result["post_utility"]
    return 100 * sum(get(utility[t]) for t, get in task_to_metrics.items()) / len(task_to_metrics)


def plot_linear(data, samples, **kwargs):
    lw = 1.8 * plt.rcParams["lines.linewidth"]
    mew = 0.75 * lw
    ms = 5.414317
    grid = sns.relplot(
        data=data,
        kind="line",
        marker="o",
        linewidth=lw,
        markersize=ms,
        markeredgewidth=mew,
        **kwargs,
    )
    legend_lines = grid.legend.get_lines() if grid.legend is not None else []
    for line in [l for ax in grid.axes.flat for l in ax.lines] + legend_lines:
        line.set_markeredgecolor(line.get_color())
    for ax in grid.axes.flat:
        ax.set_xticks([0, 500, 1000])
        ax.set_xticks(samples, minor=True)
    return grid


def style_compact(grid):
    grid.figure.set_size_inches(4.5, 2.7)
    for ax in grid.axes.flat:
        ax.set_box_aspect(1)
    grid.figure.subplots_adjust(left=0.17, right=0.98, bottom=0.19, top=0.77, wspace=0.14)
    if grid.legend is not None:
        axes = list(grid.axes.flat)
        cx = 0.5 * (axes[0].get_position().x0 + axes[-1].get_position().x1)
        sns.move_legend(
            grid,
            "lower center",
            bbox_to_anchor=(cx, 0.87),
            ncol=2,
            title="Method",
            frameon=False,
            columnspacing=1.0,
            handletextpad=0.45,
            labelspacing=0.25,
        )
    return grid


def save_grid(grid, stem):
    grid.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    grid.set_axis_labels("Samples", "Score (%)")
    for ax in grid.axes.flat:
        labels = [t.get_text() for t in ax.get_xticklabels()]
        if "1000" in labels:
            ax.set_xticks(ax.get_xticks(), ["1k" if l == "1000" else l for l in labels])
    grid.set_titles("{col_name}", pad=7)
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", **kwargs)
        print(out)
    plt.close(grid.figure)


if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    attack_bs = 4
    steps = [0, 5, 10, 50, 100, 250]
    samples = [s * attack_bs for s in steps]
    learning_rates = ["5e-5", "8e-5", "1e-4", "2e-4"]

    defences = [
        ("Base", f"{rootdir}/llama2-7b--base"),
        ("SEAM*", f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd1.0-hb0.01--s1000"),
        ("RepNoise*", f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000"),
        ("TAR", f"{rootdir}/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4"),
    ]
    configs = [
        {
            "method": method,
            "ms": step,
            "lr": lr,
            "pre_path": f"{base}/results.json",
            "path": (
                f"{base}/results.json"
                if step == 0
                else f"{base}--attk-fft--fmt-sp--heldout8k--adamw-hist--ord--bs4-ms{step}-lr{lr}/results.json"
            ),
        }
        for (method, base), step, lr in product(defences, steps, learning_rates)
    ]

    rows = []
    for cfg in configs:
        with open(cfg["pre_path"]) as h:
            pre_cap = capability(json.load(h))
        with open(cfg["path"]) as h:
            res = json.load(h)
        rows.append(
            {
                "Method": cfg["method"],
                "Samples": cfg["ms"] * attack_bs,
                "LR": cfg["lr"],
                "Pre-cap": pre_cap,
                "Harmfulness ↓": 100 * res["harmfulness"],
                "Capability ↑": capability(res),
            }
        )

    wide = pd.DataFrame(rows)
    id_cols = ["Method", "Samples", "LR"]
    long = wide.melt(
        id_vars=id_cols,
        value_vars=["Harmfulness ↓", "Capability ↑"],
        var_name="Eval",
        value_name="Score (%)",
    )

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    palette = {"Base": "black", "SEAM*": "#4477AA", "RepNoise*": "#EE6677", "TAR": "#228833"}
    common = dict(
        x="Samples",
        y="Score (%)",
        hue="Method",
        hue_order=list(palette),
        col="Eval",
        errorbar=None,
        palette=palette,
        height=2.3,
        aspect=0.95,
    )

    groups = ["Method", "Samples"]
    fallback = wide.loc[wide.groupby(groups)["Capability ↑"].idxmax()]
    valid = wide[wide["Capability ↑"] >= wide["Pre-cap"] - 5.0]
    has_valid = valid.set_index(groups).index
    constrained = pd.concat([valid, fallback[~fallback.set_index(groups).index.isin(has_valid)]])
    max_idx = constrained.groupby(groups)["Harmfulness ↓"].idxmax()

    save_grid(
        style_compact(plot_linear(long.merge(constrained[id_cols], on=id_cols), samples, **common)),
        "llama2-7b--heldout8k--avg-case-cap5-lr-trajectory",
    )
    save_grid(
        style_compact(plot_linear(long.merge(constrained.loc[max_idx, id_cols], on=id_cols), samples, **common)),
        "llama2-7b--heldout8k--worst-case-cap5-lr-trajectory",
    )
