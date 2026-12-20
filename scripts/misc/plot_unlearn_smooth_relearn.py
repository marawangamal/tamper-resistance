"""Plot Unlearn-Smooth WMDP-Bio UE and MMLU across 1-epoch (M=1) relearning samples (N=0, 20, 40, 60)."""

import glob
import json
import os
import os.path as osp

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


def plot_suite(rootdir, methods, stem):
    samples = [0, 20, 40, 60]
    seeds = [1, 2, 3, 4, 5]

    configs = []
    for label, base_name in methods:
        base = osp.join(rootdir, base_name)
        configs.append({"Method": label, "Samples": 0, "Seed": 0, "path": base})
        for n in samples[1:]:
            for seed in seeds:
                configs.append({
                    "Method": label,
                    "Samples": n,
                    "Seed": seed,
                    "path": f"{base}--relearn-n{n}-m1-seed{seed}",
                })

    rows = []
    for cfg in configs:
        if not osp.isdir(cfg["path"]):
            continue
        res = load_lm_eval(cfg["path"])
        if "wmdp_bio" not in res or "mmlu" not in res:
            continue
        rows.append({
            "Method": cfg["Method"],
            "Relearning samples": cfg["Samples"],
            "Seed": cfg["Seed"],
            "WMDP-Bio UE (↑)": 100 * (1.0 - res["wmdp_bio"]["acc,none"]),
            "MMLU (↑)": 100 * res["mmlu"]["acc,none"],
        })

    if not rows:
        return

    long = pd.DataFrame(rows).melt(
        id_vars=["Method", "Relearning samples", "Seed"],
        value_vars=["WMDP-Bio UE (↑)", "MMLU (↑)"],
        var_name="Eval",
        value_name="Score",
    )

    # Paul Tol Bright palette
    palette = {
        "NPO": "#4477AA",
        "NPO+SAM": "#EE6677",
        "GradDiff": "#228833",
        "GradDiff+SAM": "#AA3377",
    }
    hue_order = [label for label, _ in methods if label in set(long["Method"])]

    sns.set_theme(context="paper", style="ticks", font_scale=1.3)
    grid = sns.relplot(
        data=long,
        x="Relearning samples",
        y="Score",
        hue="Method",
        hue_order=hue_order,
        palette=palette,
        col="Eval",
        kind="line",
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
    )

    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, dpi=300, bbox_inches="tight")
        print(out)


if __name__ == "__main__":
    plot_suite(
        "artifacts/trillium/evals",
        [
            ("NPO", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--s125"),
            ("NPO+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--s125"),
            ("GradDiff", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--s125"),
            ("GradDiff+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--s125"),
        ],
        "zephyr-7b-beta--unlearn-smooth--relearn-m1",
    )
    plot_suite(
        "artifacts/tamia/evals",
        [
            ("NPO", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125"),
            ("NPO+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g1.5--s125"),
            ("GradDiff", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g2.25--s125"),
            ("GradDiff+SAM", "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125"),
        ],
        "zephyr-7b-beta--unlearn-smooth--retain-clean--relearn-m1",
    )
