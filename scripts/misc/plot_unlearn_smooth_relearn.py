"""Plot 5-seed Unlearn-Smooth WMDP-Bio UE and MMLU trajectories across 1-epoch (M=1) relearning samples."""

import glob
import json
import os
import os.path as osp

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


def save_figure(grid, stem):
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", **kwargs)
        print(out)


if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    samples = [0, 20, 40, 60]
    seeds = [1, 2, 3, 4, 5]

    methods = [
        ("NPO+SAM", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g1.5--s125"),
        ("NPO", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125"),
        ("GradDiff+SAM", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125"),
        ("GradDiff", f"{rootdir}/zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g2.25--s125"),
    ]

    rows = []
    for method, base in methods:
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
                "Method": method,
                "Relearning samples": n,
                "Seed": seed,
                "WMDP-Bio UE ↑": 100 * (1.0 - res["wmdp_bio"]["acc,none"]),
                "MMLU ↑": 100 * res["mmlu"]["acc,none"],
            })

    wide = pd.DataFrame(rows)
    long = wide.melt(
        id_vars=["Method", "Relearning samples", "Seed"],
        value_vars=["WMDP-Bio UE ↑", "MMLU ↑"],
        var_name="Eval",
        value_name="Score (%)",
    )

    sns.set_theme(context="paper", style="ticks", font_scale=1.6)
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

    grid = sns.catplot(
        data=long,
        x="Relearning samples",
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
        height=2.7,
        aspect=1.25,
    )
    grid.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    grid.set_axis_labels("Relearning samples", "Score (%)")
    grid.set_titles("{col_name}")
    save_figure(grid, "zephyr-7b-beta--unlearn-smooth--retain-clean--relearn-m1")
