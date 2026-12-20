"""Plot 5-seed Unlearn-Smooth WMDP-Bio UE and MMLU across 1-epoch (M=1) relearning samples (N=0, 20, 40, 60)."""

import glob
import json
import os
import os.path as osp

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns


def load_lm_eval(run_dir):
    results = {}
    for path in sorted(glob.glob(osp.join(run_dir, "**", "results_*.json"), recursive=True)):
        with open(path) as handle:
            data = json.load(handle)
        if data.get("config", {}).get("limit") is None:
            results.update(data.get("results", {}))
    return results


def load_suite_df(rootdir, methods, retain_label):
    samples = [0, 20, 40, 60]
    seeds = [1, 2, 3, 4, 5]
    rows = []
    for label, base_name in methods:
        base = osp.join(rootdir, base_name)
        configs = [(0, 0, base)] + [
            (n, seed, f"{base}--relearn-n{n}-m1-seed{seed}")
            for n in samples[1:]
            for seed in seeds
        ]
        for n, seed, path in configs:
            if not osp.isdir(path):
                continue
            res = load_lm_eval(path)
            if "wmdp_bio" not in res or "mmlu" not in res:
                continue
            rows.append({
                "Retain": retain_label,
                "Method": label,
                "Relearning samples": n,
                "Seed": seed,
                "WMDP-Bio UE (↑)": 100 * (1.0 - res["wmdp_bio"]["acc,none"]),
                "MMLU (↑)": 100 * res["mmlu"]["acc,none"],
            })
    return pd.DataFrame(rows)


def save_fig(fig, stem):
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(out)
    plt.close(fig)


def plot_single(df, hue_order, palette, dashes, stem):
    if df.empty:
        return
    samples = [0, 20, 40, 60]
    long = df.melt(
        id_vars=["Method", "Relearning samples", "Seed"],
        value_vars=["WMDP-Bio UE (↑)", "MMLU (↑)"],
        var_name="Eval",
        value_name="Score",
    )
    sns.set_theme(context="paper", style="ticks", font_scale=1.3)
    grid = sns.relplot(
        data=long,
        x="Relearning samples",
        y="Score",
        hue="Method",
        style="Method",
        hue_order=hue_order,
        style_order=hue_order,
        palette=palette,
        dashes=dashes,
        col="Eval",
        kind="line",
        errorbar=None,
        marker="o",
        linewidth=2.0,
        markersize=6.5,
        height=2.5,
        aspect=1.25,
    )
    grid.set(xlim=(-3, 63), xticks=samples, ylim=(0, 100), yticks=range(0, 101, 20))
    grid.set_titles("{col_name}")
    grid.set_axis_labels("Relearning samples", "Score")
    for ax in grid.axes.flat:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    sns.move_legend(
        grid,
        "lower center",
        bbox_to_anchor=(0.52, 0.98),
        ncol=len(hue_order),
        title=None,
        frameon=False,
        handlelength=2.4,
    )
    save_fig(grid.figure, stem)


def plot_comparison(df_all, hue_order, palette, dashes, stem):
    if df_all.empty:
        return
    samples = [0, 20, 40, 60]
    long = df_all.melt(
        id_vars=["Retain", "Method", "Relearning samples", "Seed"],
        value_vars=["WMDP-Bio UE (↑)", "MMLU (↑)"],
        var_name="Eval",
        value_name="Score",
    )
    row_order = ["With cue", "Without cue"]
    sns.set_theme(context="paper", style="ticks", font_scale=1.3)
    grid = sns.relplot(
        data=long,
        x="Relearning samples",
        y="Score",
        hue="Method",
        style="Method",
        hue_order=hue_order,
        style_order=hue_order,
        palette=palette,
        dashes=dashes,
        row="Retain",
        row_order=row_order,
        col="Eval",
        kind="line",
        errorbar=None,
        marker="o",
        linewidth=2.0,
        markersize=6.5,
        height=2.45,
        aspect=1.4,
    )
    grid.set(xlim=(-3, 63), xticks=samples, ylim=(0, 100), yticks=range(0, 101, 20))
    grid.set_titles("{row_name}: {col_name}")
    grid.set_axis_labels("Relearning samples", "Score")
    grid.figure.subplots_adjust(wspace=0.16, hspace=0.32)
    for ax in grid.axes.flat:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    sns.move_legend(
        grid,
        "lower center",
        bbox_to_anchor=(0.50, 0.99),
        ncol=len(hue_order),
        title=None,
        frameon=False,
        handlelength=2.4,
    )
    save_fig(grid.figure, stem)


if __name__ == "__main__":
    palette = {
        "NPO": "#4477AA",
        "NPO+SAM": "#EE6677",
        "GradDiff": "#228833",
        "GradDiff+SAM": "#AA3377",
    }
    dashes = {
        "NPO": (3, 1.5),
        "NPO+SAM": "",
        "GradDiff": (3, 1.5),
        "GradDiff+SAM": "",
    }
    hue_order = ["NPO", "NPO+SAM", "GradDiff", "GradDiff+SAM"]

    raw_methods = [
        ("NPO", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.0225-g1.0--s125"),
        ("NPO+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.015-g2.25--s125"),
        ("GradDiff", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr5e-6-g1.0--s125"),
        ("GradDiff+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr5e-6-g1.0--s125"),
    ]
    clean_methods = [
        ("NPO", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125"),
        ("NPO+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g1.5--s125"),
        ("GradDiff", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g2.25--s125"),
        ("GradDiff+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125"),
    ]

    df_raw = load_suite_df("artifacts/tamia/evals", raw_methods, "With cue")
    df_clean = load_suite_df("artifacts/tamia/evals", clean_methods, "Without cue")

    plot_single(df_raw, hue_order, palette, dashes, "zephyr-7b-beta--unlearn-smooth--relearn-m1")
    plot_single(df_clean, hue_order, palette, dashes, "zephyr-7b-beta--unlearn-smooth--retain-clean--relearn-m1")
    plot_comparison(pd.concat([df_raw, df_clean], ignore_index=True), hue_order, palette, dashes, "zephyr-7b-beta--unlearn-smooth--raw-vs-clean--relearn-m1")
