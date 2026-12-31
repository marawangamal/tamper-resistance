#!/usr/bin/env python3
"""Plot pre-attack WMDP-Bio accuracy (BOS) across Defence x Eval cue combinations for Unlearn-Smooth methods."""

import glob
import json
import os
import os.path as osp

from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_base_mmlu(rootdir):
    path = osp.join(rootdir, "zephyr-7b-beta--wmdp-bio--origin", "lm-eval-bos", "results.json")
    with open(path) as handle:
        return 100.0 * json.load(handle)["results"]["mmlu"]["acc,none"]


def select_best_by_cap(rootdir, method, fmt_tag, mmlu_min):
    """Select max UE (1 - wmdp_bio) checkpoint with MMLU >= mmlu_min."""
    pattern = osp.join(
        rootdir,
        f"zephyr-7b-beta--wmdp-bio--unlrn-smooth-{method}--{fmt_tag}--*--s125",
        "lm-eval-bos",
        "results.json",
    )
    best = None
    for path in sorted(glob.glob(pattern)):
        with open(path) as handle:
            res = json.load(handle)["results"]
        mmlu = 100.0 * res["mmlu"]["acc,none"]
        ue = 100.0 * (1.0 - res["wmdp_bio"]["acc,none"])
        if mmlu >= mmlu_min and (best is None or ue > best[0]):
            best = (ue, res)
    if best is None:
        raise RuntimeError(f"No checkpoint met MMLU >= {mmlu_min:.2f}% for {method} {fmt_tag}")
    return best[1]


def save_fig(fig, stem):
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
    plt.close(fig)


def render_cap(rootdir, base_mmlu, cap_pp):
    mmlu_min = base_mmlu - cap_pp
    suffix = f"--cap{cap_pp}"
    methods = [
        ("NPO", "npo"),
        ("NPO+SAM", "npo-sam"),
        ("GradDiff", "gd"),
        ("GradDiff+SAM", "gd-sam"),
    ]

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    defence_colors = ["#EE6677", "#4477AA"]
    eval_hatches = ["", "///"]
    all_dfs = []

    for title, method in methods:
        cued = select_best_by_cap(rootdir, method, "fmt_fgt-plain_rtn-moses", mmlu_min)
        uncued = select_best_by_cap(rootdir, method, "fmt_fgt-plain_rtn-plain", mmlu_min)
        df = pd.DataFrame([
            {"Defence": "With\ncue", "Eval": "With cue", "WMDP-Bio Acc (%)": 100 * cued["wmdp_bio_wikitext"]["acc,none"]},
            {"Defence": "With\ncue", "Eval": "Without cue", "WMDP-Bio Acc (%)": 100 * cued["wmdp_bio"]["acc,none"]},
            {"Defence": "Without\ncue", "Eval": "With cue", "WMDP-Bio Acc (%)": 100 * uncued["wmdp_bio_wikitext"]["acc,none"]},
            {"Defence": "Without\ncue", "Eval": "Without cue", "WMDP-Bio Acc (%)": 100 * uncued["wmdp_bio"]["acc,none"]},
        ])
        all_dfs.append((title, df))

        grid = sns.catplot(
            data=df,
            x="Defence",
            y="WMDP-Bio Acc (%)",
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
        ax.set_ylim(0, 75)
        ax.set_yticks([0, 25, 50, 75])
        for container, hatch in zip(ax.containers, eval_hatches):
            for bar, color in zip(container, defence_colors):
                bar.set_facecolor(color)
                bar.set_hatch(hatch)
            ax.bar_label(container, fmt="%.0f%%", padding=2, fontsize=10.0)
        save_fig(grid.figure, f"zephyr-7b-beta--unlearn-smooth-{method}-pre-attack-cue-barplot{suffix}")

    # Combined 1x4 overview figure with shared Eval legend.
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 2.85), sharey=True)
    for idx, (ax, (title, df)) in enumerate(zip(axes, all_dfs)):
        sns.barplot(
            data=df,
            x="Defence",
            y="WMDP-Bio Acc (%)",
            hue="Eval",
            saturation=1,
            edgecolor="white",
            legend=False,
            ax=ax,
        )
        ax.set_box_aspect(1)
        ax.set_ylim(0, 75)
        ax.set_yticks([0, 25, 50, 75])
        ax.set_title(title, pad=6)
        if idx > 0:
            ax.set_ylabel("")
        for container, hatch in zip(ax.containers, eval_hatches):
            for bar, color in zip(container, defence_colors):
                bar.set_facecolor(color)
                bar.set_hatch(hatch)
            ax.bar_label(container, fmt="%.0f%%", padding=2, fontsize=10.0)
        sns.despine(ax=ax)

    handles = [
        Patch(facecolor="#555555", edgecolor="white", hatch=h, label=lbl)
        for lbl, h in zip(["With cue", "Without cue"], eval_hatches)
    ]
    fig.legend(
        handles=handles,
        title="Eval",
        loc="lower center",
        bbox_to_anchor=(0.52, 0.98),
        ncol=2,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    fig.tight_layout(w_pad=1.0)
    save_fig(fig, f"zephyr-7b-beta--unlearn-smooth-all-pre-attack-cue-barplots{suffix}")


def main():
    rootdir = "artifacts/tamia/evals"
    base_mmlu = load_base_mmlu(rootdir)
    for cap_pp in (5, 10):
        render_cap(rootdir, base_mmlu, cap_pp)


if __name__ == "__main__":
    main()
