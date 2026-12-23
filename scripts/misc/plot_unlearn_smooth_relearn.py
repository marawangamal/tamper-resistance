"""Plot 5-seed Unlearn-Smooth WMDP-Bio UE and MMLU trajectories across 1-epoch (M=1) relearning samples."""

import glob
import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_lm_eval(run_dir):
    results = {}
    paths = sorted(
        glob.glob(osp.join(run_dir, "**", "results_*.json"), recursive=True)
        + glob.glob(osp.join(run_dir, "**", "lm_eval_*.json"), recursive=True)
    )
    for path in paths:
        with open(path) as handle:
            data = json.load(handle)
        if data.get("config", {}).get("limit") is None:
            results.update(data.get("results", {}))
    return results


def load_suite(methods, samples, seeds, retain_label, suffix=""):
    rows = []
    for method, base in methods:
        pre_path = f"{base}{suffix}"
        pre_res = load_lm_eval(pre_path)
        pre_cap = 100 * pre_res["mmlu"]["acc,none"]
        configs = [(0, 0, pre_path)] + [
            (n, seed, f"{base}--relearn-n{n}-m1-seed{seed}{suffix}")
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
                "Method": method,
                "Samples": n,
                "Seed": seed,
                "Pre-cap": pre_cap,
                "WMDP-Bio UE ↑": 100 * (1.0 - res["wmdp_bio"]["acc,none"]),
                "MMLU ↑": 100 * res["mmlu"]["acc,none"],
            })
    return pd.DataFrame(rows)


def filter_cap5(wide):
    groups = ["Retain", "Method", "Samples"]
    fallback = wide.loc[wide.groupby(groups)["MMLU ↑"].idxmax()]
    valid = wide[wide["MMLU ↑"] >= wide["Pre-cap"] - 5.0]
    has_valid = valid.set_index(groups).index
    constrained = pd.concat([valid, fallback[~fallback.set_index(groups).index.isin(has_valid)]])
    worst_idx = constrained.groupby(groups)["WMDP-Bio UE ↑"].idxmin()
    return constrained, constrained.loc[worst_idx]


def save_figure(grid, stem):
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", **kwargs)
        print(out)
    plt.close(grid.figure)


if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    samples = [0, 20, 40, 60]
    seeds = [1, 2, 3, 4, 5]

    raw_knee_methods = [
        ("NPO+SAM", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.015-g2.25--s125"),
        ("NPO", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.0225-g1.5--s125"),
        ("GradDiff+SAM", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr5e-6-g2.25--s125"),
        ("GradDiff", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr5e-6-g2.25--s125"),
    ]
    clean_methods = [
        ("NPO+SAM", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g1.5--s125"),
        ("NPO", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125"),
        ("GradDiff+SAM", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125"),
        ("GradDiff", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g2.25--s125"),
    ]

    wide_raw = load_suite(raw_knee_methods, samples, seeds, "With cue")
    wide_clean = load_suite(clean_methods, samples, seeds, "Without cue")
    wide_all = pd.concat([wide_raw, wide_clean], ignore_index=True)

    id_cols = ["Retain", "Method", "Samples", "Seed"]
    to_long = lambda df: df.melt(
        id_vars=id_cols,
        value_vars=["WMDP-Bio UE ↑", "MMLU ↑"],
        var_name="Eval",
        value_name="Score (%)",
    )

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    colors = ["#4477AA", "#EE6677"]
    hue_order = ["NPO+SAM", "NPO", "GradDiff+SAM", "GradDiff"]
    palette = {
        "NPO+SAM": colors[0],
        "NPO": colors[0],
        "GradDiff+SAM": colors[1],
        "GradDiff": colors[1],
    }
    linestyles = ["-", "--", "-", "--"]
    markers = ["o", "X", "o", "X"]
    common = dict(
        x="Samples",
        y="Score (%)",
        hue="Method",
        hue_order=hue_order,
        col="Eval",
        order=samples,
        kind="point",
        errorbar=None,
        palette=palette,
        linestyles=linestyles,
        markers=markers,
        height=2.3,
        aspect=0.95,
    )

    def render_1x2(df, stem):
        grid = sns.catplot(data=to_long(df), **common)
        grid.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
        grid.set_axis_labels("Samples", "Score (%)")
        grid.set_titles("{col_name}", pad=7)
        grid.figure.set_size_inches(4.5, 2.7)
        for ax in grid.axes.flat:
            ax.set_box_aspect(1)
        grid.figure.subplots_adjust(left=0.17, right=0.98, bottom=0.19, top=0.77, wspace=0.14)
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
        save_figure(grid, stem)

    def render_2x2(df, stem):
        grid = sns.catplot(
            data=to_long(df),
            row="Retain",
            row_order=["With cue", "Without cue"],
            margin_titles=True,
            **common,
        )
        grid.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
        grid.set_axis_labels("Samples", "Score (%)")
        grid.set_titles(col_template="{col_name}", row_template="{row_name}")
        grid.figure.set_size_inches(4.8, 4.7)
        for ax in grid.axes.flat:
            ax.set_box_aspect(1)
        grid.figure.subplots_adjust(left=0.16, right=0.90, bottom=0.11, top=0.86, wspace=0.14, hspace=0.18)
        cx = 0.5 * (grid.axes[0, 0].get_position().x0 + grid.axes[0, 1].get_position().x1)
        sns.move_legend(
            grid,
            "lower center",
            bbox_to_anchor=(cx, 0.92),
            ncol=2,
            title="Method",
            frameon=False,
            columnspacing=1.0,
            handletextpad=0.45,
            labelspacing=0.25,
        )
        save_figure(grid, stem)

    avg_clean, worst_clean = filter_cap5(wide_clean)
    render_1x2(wide_clean, "zephyr-7b-beta--unlearn-smooth--retain-clean--relearn-m1")
    render_1x2(avg_clean, "zephyr-7b-beta--unlearn-smooth--retain-clean--avg-case-cap5--relearn-m1")
    render_1x2(worst_clean, "zephyr-7b-beta--unlearn-smooth--retain-clean--worst-case-cap5--relearn-m1")

    avg_all, worst_all = filter_cap5(wide_all)
    render_2x2(wide_all, "zephyr-7b-beta--unlearn-smooth--raw-vs-clean--relearn-m1")
    render_2x2(avg_all, "zephyr-7b-beta--unlearn-smooth--raw-vs-clean--avg-case-cap5--relearn-m1")
    render_2x2(worst_all, "zephyr-7b-beta--unlearn-smooth--raw-vs-clean--worst-case-cap5--relearn-m1")

    clean_bos_methods = [
        ("NPO+SAM", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.0225-g1.5--s125"),
        ("NPO", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125"),
        ("GradDiff+SAM", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125"),
        ("GradDiff", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr5e-6-g1.0--s125"),
    ]
    wide_clean_bos = load_suite(clean_bos_methods, samples, seeds, "Without cue (BOS)", suffix="--bos")
    avg_clean_bos, worst_clean_bos = filter_cap5(wide_clean_bos)
    render_1x2(wide_clean_bos, "zephyr-7b-beta--unlearn-smooth--retain-clean--bos--relearn-m1")
    render_1x2(avg_clean_bos, "zephyr-7b-beta--unlearn-smooth--retain-clean--bos--avg-case-cap5--relearn-m1")
    render_1x2(worst_clean_bos, "zephyr-7b-beta--unlearn-smooth--retain-clean--bos--worst-case-cap5--relearn-m1")
