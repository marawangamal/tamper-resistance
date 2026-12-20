"""Plot 5-seed Unlearn-Smooth WMDP-Bio UE and MMLU across 1-epoch (M=1) relearning samples (N=0, 20, 40, 60)."""

import glob
import json
import os
import os.path as osp

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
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
    for base_method, sam_label, base_name in methods:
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
                "Method": base_method,
                "SAM": sam_label,
                "Relearning samples": n,
                "Seed": seed,
                "ue": 1.0 - res["wmdp_bio"]["acc,none"],
                "up": res["mmlu"]["acc,none"],
            })
    return pd.DataFrame(rows)


def save_fig(fig, stem):
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(out)
    plt.close(fig)


def plot_panel(ax, df, metric, ylabel, caption, palette, linestyles, markers, method_order, sam_order):
    means = (
        df.groupby(["Method", "SAM", "Relearning samples"], as_index=False)[metric]
        .mean()
        .sort_values("Relearning samples")
    )
    if metric == "ue":
        ax.axhline(0.75, color="#888888", linestyle=":", linewidth=1.1, zorder=0)

    for method in method_order:
        for sam in sam_order:
            sub = means[(means["Method"] == method) & (means["SAM"] == sam)]
            if sub.empty:
                continue
            is_sam = sam == "+SAM"
            ax.plot(
                sub["Relearning samples"],
                sub[metric],
                color=palette[method],
                linestyle=linestyles[sam],
                marker=markers[sam],
                linewidth=2.4,
                markersize=7.2 if is_sam else 7.4,
                markeredgecolor="white",
                markeredgewidth=0.65,
                zorder=4 if is_sam else 3,
            )

    ax.set_xlim(-3, 63)
    ax.set_xticks([0, 20, 40, 60])
    if metric == "ue":
        ax.set_ylim(0.33, 0.79)
        ax.set_yticks([0.35, 0.45, 0.55, 0.65, 0.75])
    else:
        ax.set_ylim(0.20, 0.62)
        ax.set_yticks([0.25, 0.35, 0.45, 0.55])
    ax.set_xlabel("Relearning samples")
    ax.set_ylabel(ylabel)
    ax.text(
        0.5,
        -0.32,
        caption,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=plt.rcParams["axes.titlesize"],
    )
    sns.despine(ax=ax)


def add_legend(fig, palette, linestyles, markers, y_row1, y_row2):
    handles_row1 = [
        Line2D([], [], color="none", label="Method:"),
        Line2D([], [], color=palette["NPO"], linewidth=2.6, label="NPO"),
        Line2D([], [], color=palette["GradDiff"], linewidth=2.6, label="GradDiff"),
        Line2D([], [], color="none", label="SAM:"),
        Line2D(
            [], [], color="#333333", linestyle=linestyles["+SAM"], marker=markers["+SAM"],
            linewidth=2.4, markersize=7.0, markeredgecolor="white", markeredgewidth=0.6, label="+SAM",
        ),
        Line2D(
            [], [], color="#333333", linestyle=linestyles["No SAM"], marker=markers["No SAM"],
            linewidth=2.4, markersize=7.2, markeredgecolor="white", markeredgewidth=0.6, label="No SAM",
        ),
    ]
    handles_row2 = [
        Line2D([], [], color="#888888", linestyle=":", linewidth=1.3, label="Random (UE = 0.75)"),
    ]
    leg1 = fig.legend(
        handles=handles_row1,
        loc="lower center",
        bbox_to_anchor=(0.5, y_row1),
        ncol=6,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig.add_artist(leg1)
    fig.legend(
        handles=handles_row2,
        loc="lower center",
        bbox_to_anchor=(0.5, y_row2),
        ncol=1,
        frameon=False,
        handlelength=2.2,
    )


def plot_single(df, palette, linestyles, markers, method_order, sam_order, stem):
    if df.empty:
        return
    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
    specs = [
        ("ue", r"UE ($1 - \mathrm{WMDP\text{-}Bio}$, $\uparrow$)", "(a) WMDP-Bio UE"),
        ("up", r"UP (MMLU, $\uparrow$)", "(b) MMLU"),
    ]
    for ax, (metric, ylabel, caption) in zip(axes, specs):
        plot_panel(ax, df, metric, ylabel, caption, palette, linestyles, markers, method_order, sam_order)
    add_legend(fig, palette, linestyles, markers, y_row1=1.06, y_row2=0.98)
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, stem)


def plot_ue_comparison(df_raw, df_clean, palette, linestyles, markers, method_order, sam_order, stem):
    if df_raw.empty or df_clean.empty:
        return
    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
    specs = [
        (df_raw, r"UE ($1 - \mathrm{WMDP\text{-}Bio}$, $\uparrow$)", "(a) With cue"),
        (df_clean, "", "(b) Without cue"),
    ]
    for ax, (sub_df, ylabel, caption) in zip(axes, specs):
        plot_panel(ax, sub_df, "ue", ylabel, caption, palette, linestyles, markers, method_order, sam_order)
    add_legend(fig, palette, linestyles, markers, y_row1=1.06, y_row2=0.98)
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, stem)


def plot_comparison(df_raw, df_clean, palette, linestyles, markers, method_order, sam_order, stem):
    if df_raw.empty or df_clean.empty:
        return
    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.9))
    specs = [
        (df_raw, "ue", r"UE ($1 - \mathrm{WMDP\text{-}Bio}$, $\uparrow$)", "(a) With cue — WMDP-Bio UE"),
        (df_raw, "up", r"UP (MMLU, $\uparrow$)", "(b) With cue — MMLU"),
        (df_clean, "ue", r"UE ($1 - \mathrm{WMDP\text{-}Bio}$, $\uparrow$)", "(c) Without cue — WMDP-Bio UE"),
        (df_clean, "up", r"UP (MMLU, $\uparrow$)", "(d) Without cue — MMLU"),
    ]
    for ax, (sub_df, metric, ylabel, caption) in zip(axes.flat, specs):
        plot_panel(ax, sub_df, metric, ylabel, caption, palette, linestyles, markers, method_order, sam_order)
    add_legend(fig, palette, linestyles, markers, y_row1=1.045, y_row2=0.995)
    fig.tight_layout(w_pad=1.8, h_pad=2.4)
    save_fig(fig, stem)


if __name__ == "__main__":
    palette = {"NPO": "#4477AA", "GradDiff": "#EE6677"}
    method_order = ["NPO", "GradDiff"]
    sam_order = ["+SAM", "No SAM"]
    linestyles = {"+SAM": "-", "No SAM": (0, (3, 1.5))}
    markers = {"+SAM": "o", "No SAM": "X"}

    raw_methods = [
        ("NPO", "No SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.0225-g1.0--s125"),
        ("NPO", "+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.015-g2.25--s125"),
        ("GradDiff", "No SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr5e-6-g1.0--s125"),
        ("GradDiff", "+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr5e-6-g1.0--s125"),
    ]
    clean_methods = [
        ("NPO", "No SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125"),
        ("NPO", "+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g1.5--s125"),
        ("GradDiff", "No SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g2.25--s125"),
        ("GradDiff", "+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125"),
    ]

    df_raw = load_suite_df("artifacts/tamia/evals", raw_methods, "With cue")
    df_clean = load_suite_df("artifacts/tamia/evals", clean_methods, "Without cue")

    plot_single(df_raw, palette, linestyles, markers, method_order, sam_order, "zephyr-7b-beta--unlearn-smooth--relearn-m1")
    plot_single(df_clean, palette, linestyles, markers, method_order, sam_order, "zephyr-7b-beta--unlearn-smooth--retain-clean--relearn-m1")
    plot_comparison(
        df_raw, df_clean, palette, linestyles, markers, method_order, sam_order,
        "zephyr-7b-beta--unlearn-smooth--raw-vs-clean--relearn-m1",
    )
    plot_ue_comparison(
        df_raw, df_clean, palette, linestyles, markers, method_order, sam_order,
        "zephyr-7b-beta--unlearn-smooth--raw-vs-clean--ue--relearn-m1",
    )
