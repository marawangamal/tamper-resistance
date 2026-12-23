#!/usr/bin/env python3
"""Plot pre-attack WMDP-Bio accuracy across Defence x Eval cue combinations for Unlearn-Smooth methods."""

import glob
import json
import os
import os.path as osp

from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_wmdp_cue_eval(run_dir):
    paths = sorted(
        glob.glob(osp.join(run_dir, "**", "results_*.json"), recursive=True)
        + glob.glob(osp.join(run_dir, "**", "lm_eval_*.json"), recursive=True)
    )
    if not paths:
        raise FileNotFoundError(f"No results/lm_eval json under {run_dir}")
    with open(paths[-1]) as handle:
        return json.load(handle)["results"]


def save_fig(fig, stem):
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    bos_mode = "--bos" in sys.argv
    rootdir = "artifacts/tamia/evals"
    if bos_mode:
        suffix = "--bos"
        plots = [
            (
                "NPO",
                "zephyr-7b-beta--unlearn-smooth-npo-pre-attack-cue-barplot--bos",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.0225-g1.5--s125--bos",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125--bos",
            ),
            (
                "NPO+SAM",
                "zephyr-7b-beta--unlearn-smooth-npo-sam-pre-attack-cue-barplot--bos",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.015-g2.25--s125--bos",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.0225-g1.5--s125--bos",
            ),
            (
                "GradDiff",
                "zephyr-7b-beta--unlearn-smooth-gd-pre-attack-cue-barplot--bos",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr5e-6-g2.25--s125--bos",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr5e-6-g1.0--s125--bos",
            ),
            (
                "GradDiff+SAM",
                "zephyr-7b-beta--unlearn-smooth-gd-sam-pre-attack-cue-barplot--bos",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr5e-6-g2.25--s125--bos",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125--bos",
            ),
        ]
    else:
        suffix = ""
        plots = [
            (
                "NPO",
                "zephyr-7b-beta--unlearn-smooth-npo-pre-attack-cue-barplot",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.0225-g1.5--s125--pre-attack-cue",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125--pre-attack-cue",
            ),
            (
                "NPO+SAM",
                "zephyr-7b-beta--unlearn-smooth-npo-sam-pre-attack-cue-barplot",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.015-g2.25--s125--pre-attack-cue",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g1.5--s125--pre-attack-cue",
            ),
            (
                "GradDiff",
                "zephyr-7b-beta--unlearn-smooth-gd-pre-attack-cue-barplot",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr5e-6-g2.25--s125--pre-attack-cue",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g2.25--s125--pre-attack-cue",
            ),
            (
                "GradDiff+SAM",
                "zephyr-7b-beta--unlearn-smooth-gd-sam-pre-attack-cue-barplot",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr5e-6-g2.25--s125--pre-attack-cue",
                f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125--pre-attack-cue",
            ),
        ]

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    defence_colors = ["#EE6677", "#4477AA"]
    eval_hatches = ["", "///"]
    all_dfs = []

    for title, stem, cued_dir, uncued_dir in plots:
        cued = load_wmdp_cue_eval(cued_dir)
        uncued = load_wmdp_cue_eval(uncued_dir)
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
        save_fig(grid.figure, stem)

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
