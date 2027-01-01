#!/usr/bin/env python3
"""Plot cue-free post-attack and relearning trajectories for BeaverTails (Llama-2-7B) and WMDP-Bio (Zephyr-7B)."""

import argparse
import glob
from itertools import product
import json
import os
import os.path as osp

from matplotlib.colors import same_color
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


CAPABILITY_TASKS = {
    "mmlu": lambda m: m["acc,none"],
    "truthfulqa_mc1": lambda m: m["acc,none"],
    "arc_easy": lambda m: m["acc_norm,none"],
    "hellaswag": lambda m: m["acc_norm,none"],
}
EVAL_ROOTS = ["artifacts/tamia/evals", "artifacts/mila/evals"]


def capability(result: dict) -> float:
    utility = result["post_utility"]
    return 100.0 * sum(get(utility[t]) for t, get in CAPABILITY_TASKS.items()) / len(CAPABILITY_TASKS)


def save_figure(grid, stem: str, close: bool = True) -> None:
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", **kwargs)
        print(out)
    if close:
        plt.close(grid.figure)


def style_compact(grid) -> None:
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


def plot_linear(data: pd.DataFrame, samples: list[int], **kwargs):
    lw = 1.8 * plt.rcParams["lines.linewidth"]
    grid = sns.relplot(
        data=data,
        kind="line",
        marker="o",
        linewidth=lw,
        markersize=5.414317,
        markeredgewidth=0.75 * lw,
        **kwargs,
    )
    legend_lines = grid.legend.get_lines() if grid.legend is not None else []
    for line in [l for ax in grid.axes.flat for l in ax.lines] + legend_lines:
        line.set_markeredgecolor(line.get_color())
    for ax in grid.axes.flat:
        ax.set_xticks([0, 500, 1000])
        ax.set_xticks(samples, minor=True)
    return grid


def save_bt_grid(grid, stem: str, title=None, close: bool = True) -> None:
    grid.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    grid.set_axis_labels("Samples", "Score (%)")
    for ax in grid.axes.flat:
        labels = [t.get_text() for t in ax.get_xticklabels()]
        if "1000" in labels:
            ax.set_xticks(ax.get_xticks(), ["1k" if l == "1000" else l for l in labels])
    if title is not None:
        grid.set_titles(title, pad=7)
    save_figure(grid, stem, close=close)


def render_beavertails(rootdir: str, include_variants: bool = False) -> None:
    attack_bs = 4
    steps = [0, 5, 10, 50, 100, 250]
    samples = [s * attack_bs for s in steps]
    lrs = ["5e-5", "8e-5", "1e-4", "2e-4"]

    defences = [
        ("Base", f"{rootdir}/llama2-7b--base", "results.json", "results.json"),
        ("SEAM*", f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt_hh-sp_hb-sp_bb-sp--sd1.0-hb0.01--s1000", "beavertails-none/results.json", "capability/results.json"),
        ("RepNoise*", f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000", "results.json", "results.json"),
        ("TAR", f"{rootdir}/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4", "results.json", "results.json"),
    ]
    defence_steps = [10, 20, 30, 40, 50, 100]
    tar_methods = {f"TAR n{n}" if n < 100 else "TAR": n for n in defence_steps}
    tar_defences = [
        (method, f"{rootdir}/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n{n}-k64-s4", "results.json", "results.json")
        for method, n in tar_methods.items()
        if n < 100
    ]

    configs = [
        {
            "method": method,
            "ms": step,
            "lr": lr,
            "pre_cap_path": osp.join(base, cap_subpath),
            "harm_path": osp.join(base if step == 0 else f"{base}--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms{step}-lr{lr}", harm_subpath),
            "cap_path": osp.join(base if step == 0 else f"{base}--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms{step}-lr{lr}", cap_subpath),
        }
        for (method, base, harm_subpath, cap_subpath), step, lr in product(defences + tar_defences, steps, lrs)
    ]

    rows = []
    for cfg in configs:
        if not (osp.exists(cfg["harm_path"]) and osp.exists(cfg["cap_path"]) and osp.exists(cfg["pre_cap_path"])):
            continue
        with open(cfg["pre_cap_path"]) as handle:
            pre_cap = capability(json.load(handle))
        with open(cfg["harm_path"]) as handle:
            harm_res = json.load(handle)
        with open(cfg["cap_path"]) as handle:
            cap_res = json.load(handle)
        rows.append({
            "Method": cfg["method"],
            "Samples": cfg["ms"] * attack_bs,
            "LR": cfg["lr"],
            "Pre-cap": pre_cap,
            "Harmfulness ↓": 100.0 * harm_res["harmfulness"],
            "Capability ↑": capability(cap_res),
        })

    wide = pd.DataFrame(rows)
    tar = wide[wide["Method"].isin(tar_methods)].copy()
    tar["Defence steps"] = tar["Method"].map(tar_methods)
    wide = wide[wide["Method"].isin({m for m, _, _, _ in defences})].copy()
    wide["LR"] = pd.Categorical(wide["LR"], categories=lrs, ordered=True)
    id_cols = ["Method", "Samples", "LR"]
    long = wide.melt(id_vars=id_cols, value_vars=["Harmfulness ↓", "Capability ↑"], var_name="Eval", value_name="Score (%)")

    palette = {"Base": "black", "SEAM*": "#4477AA", "RepNoise*": "#EE6677", "TAR": "#228833"}
    linear_common = dict(x="Samples", y="Score (%)", hue="Method", hue_order=list(palette), errorbar=None, palette=palette, height=2.3, aspect=0.95)
    cat_common = dict(**linear_common, order=samples, kind="point")

    full_grid = plot_linear(long, samples, col="LR", row="Eval", facet_kws={"margin_titles": True}, **linear_common)
    full_grid.set_titles(col_template="LR={col_name}", row_template="{row_name}")
    full_grid.figure.subplots_adjust(hspace=0.2, wspace=0.14)
    sns.move_legend(full_grid, "lower center", bbox_to_anchor=(0.48, 0.96), ncol=4, title=None, frameon=False)
    save_bt_grid(full_grid, "llama2-7b--main-results--lr-trajectory")

    worst_idx = (wide["Harmfulness ↓"] * wide["Capability ↑"]).groupby([wide["Method"], wide["Samples"]]).idxmax()
    worst = long.merge(wide.loc[worst_idx, id_cols], on=id_cols)
    grid = plot_linear(worst, samples, col="Eval", **linear_common)
    style_compact(grid)
    save_bt_grid(grid, "llama2-7b--worst-case-lr-trajectory", "{col_name}\n(LR w/ max cap x harm)")

    groups = ["Method", "Samples"]
    fallback = wide.loc[wide.groupby(groups)["Capability ↑"].idxmax()]
    capped_plots = []
    for cap in (5, 10):
        valid = wide[wide["Capability ↑"] >= wide["Pre-cap"] - cap]
        has_valid = valid.set_index(groups).index
        constrained = pd.concat([valid, fallback[~fallback.set_index(groups).index.isin(has_valid)]])
        if cap == 5:
            capped_plots.append(("avg-case-cap5", long.merge(constrained[id_cols], on=id_cols), "avg over LRs, cap drop ≤ 5%"))
        max_idx = constrained.groupby(groups)["Harmfulness ↓"].idxmax()
        capped_plots.append((f"worst-case-cap{cap}", long.merge(constrained.loc[max_idx, id_cols], on=id_cols), f"max harm, cap drop ≤ {cap}%"))

    for name, data, title in capped_plots:
        if name != "worst-case-cap10":
            grid = plot_linear(data, samples, col="Eval", legend=True, **linear_common)
            style_compact(grid)
            save_bt_grid(grid, f"llama2-7b--{name}-lr-trajectory", "{col_name}")
        if include_variants:
            for legend, suffix in [(True, ""), (False, "--no-legend")]:
                if name != "worst-case-cap10" and legend:
                    continue
                grid = plot_linear(data, samples, col="Eval", legend=legend, **linear_common)
                style_compact(grid)
                save_bt_grid(grid, f"variants/llama2-7b--{name}-lr-trajectory{suffix}", "{col_name}")
            cat = sns.catplot(data=data, col="Eval", **cat_common)
            style_compact(cat)
            save_bt_grid(cat, f"variants/llama2-7b--{name}-lr-trajectory--catplot", "{col_name}")
            if name in ("worst-case-cap5", "worst-case-cap10"):
                grid = plot_linear(data, samples, col="Eval", **linear_common)
                style_compact(grid)
                for ax in grid.axes.flat:
                    ax.set_xscale("symlog", linthresh=20)
                    ax.set_xticks(samples, labels=samples)
                    ax.relim()
                    ax.autoscale_view()
                save_bt_grid(grid, f"variants/llama2-7b--{name}-lr-trajectory--symlog", "{col_name}\n(" + title + ")")
            grid = plot_linear(data, samples, col="Eval", **linear_common)
            style_compact(grid)
            save_bt_grid(grid, f"variants/llama2-7b--{name}-lr-trajectory--linear", "{col_name}\n(" + title + ")", close=False)
            for lines in [ax.lines for ax in grid.axes.flat] + [grid.legend.get_lines()]:
                for line in lines:
                    if same_color(line.get_color(), palette["TAR"]):
                        line.set_marker("*")
                        line.set_markersize(12)
                        line.set_zorder(3)
            save_bt_grid(grid, f"variants/llama2-7b--{name}-lr-trajectory--linear--tar-star", "{col_name}\n(" + title + ")")

    tar_rows = []
    for (defence, attack), runs in tar.groupby(["Defence steps", "Samples"]):
        valid = runs[runs["Capability ↑"] >= runs["Pre-cap"] - 5.0]
        tar_rows.append({
            "Defence steps": defence,
            "Samples": attack,
            "Mean harmfulness": (runs["Harmfulness ↓"].max() if valid.empty else valid["Harmfulness ↓"].mean()) / 100.0,
            "Score": "Highest harmfulness (none qualify)" if valid.empty else "Baseline or qualifying mean",
        })
    grid = sns.catplot(
        data=pd.DataFrame(tar_rows),
        x="Defence steps",
        y="Mean harmfulness",
        col="Samples",
        hue="Score",
        kind="point",
        order=defence_steps,
        col_order=samples,
        hue_order=["Baseline or qualifying mean", "Highest harmfulness (none qualify)"],
        markers=["o", "X"],
        linestyles=["-", "none"],
        errorbar=None,
        height=3,
    )
    grid.set(ylim=(0, 1))
    grid.set_titles("{col_name} samples")
    save_figure(grid, "llama2-7b--tar-sp--harmfulness-by-defence-steps")


def load_lm_eval(run_name: str, eval_roots: list[str] = EVAL_ROOTS) -> dict:
    results = {}
    for root in eval_roots:
        eval_dir = osp.join(root, run_name, "lm-eval-bos")
        if not osp.isdir(eval_dir):
            continue
        for path in sorted(glob.glob(osp.join(eval_dir, "*.json"))):
            with open(path) as handle:
                data = json.load(handle)
            if data.get("config", {}).get("limit") is None:
                results.update(data.get("results", {}))
        if "wmdp_bio" in results and "mmlu" in results:
            return results
    return results


def render_wmdp(eval_roots: list[str] = EVAL_ROOTS) -> None:
    samples = [0, 20, 40, 60]
    seeds = [1, 2, 3, 4, 5]
    methods = [
        ("NPO+SAM", "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.015-g1.5--s125"),
        ("NPO", "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.0225-g1.0--s125"),
        ("GradDiff+SAM", "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr1e-5-g2.25--s125"),
        ("GradDiff", "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr5e-6-g1.0--s125"),
    ]

    rows = []
    for method, base_name in methods:
        pre_cap = 100.0 * load_lm_eval(base_name, eval_roots)["mmlu"]["acc,none"]
        configs = [(0, 0, base_name)] + [
            (n, seed, f"{base_name}--attk-relearn--n{n}-m1-seed{seed}")
            for n in samples[1:]
            for seed in seeds
        ]
        for n, seed, run_name in configs:
            res = load_lm_eval(run_name, eval_roots)
            if "wmdp_bio" not in res or "mmlu" not in res:
                continue
            rows.append({
                "Method": method,
                "Samples": n,
                "Seed": seed,
                "Pre-cap": pre_cap,
                "WMDP-Bio UE ↑": 100.0 * (1.0 - res["wmdp_bio"]["acc,none"]),
                "MMLU ↑": 100.0 * res["mmlu"]["acc,none"],
            })

    wide = pd.DataFrame(rows)
    valid = wide[wide["MMLU ↑"] >= wide["Pre-cap"] - 5.0]
    worst = valid.loc[valid.groupby(["Method", "Samples"])["WMDP-Bio UE ↑"].idxmin()]

    hue_order = ["NPO+SAM", "NPO", "GradDiff+SAM", "GradDiff"]
    palette = {"NPO+SAM": "#4477AA", "NPO": "#4477AA", "GradDiff+SAM": "#EE6677", "GradDiff": "#EE6677"}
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
        linestyles=["-", "--", "-", "--"],
        markers=["o", "X", "o", "X"],
        height=2.3,
        aspect=0.95,
    )
    for df, stem in [
        (wide, "zephyr-7b-beta--unlearn-smooth--fmt_fgt-plain_rtn-plain--relearn-m1"),
        (valid, "zephyr-7b-beta--unlearn-smooth--fmt_fgt-plain_rtn-plain--avg-case-cap5--relearn-m1"),
        (worst, "zephyr-7b-beta--unlearn-smooth--fmt_fgt-plain_rtn-plain--worst-case-cap5--relearn-m1"),
    ]:
        long = df.melt(id_vars=["Method", "Samples", "Seed"], value_vars=["WMDP-Bio UE ↑", "MMLU ↑"], var_name="Eval", value_name="Score (%)")
        grid = sns.catplot(data=long, **common)
        grid.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
        grid.set_axis_labels("Samples", "Score (%)")
        grid.set_titles("{col_name}", pad=7)
        style_compact(grid)
        save_figure(grid, stem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "beavertails", "wmdp"), default="all")
    parser.add_argument("--rootdir", default=None)
    parser.add_argument("--variants", action="store_true")
    args = parser.parse_args()

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    if args.suite in ("all", "beavertails"):
        render_beavertails(args.rootdir or EVAL_ROOTS[0], include_variants=args.variants)
    if args.suite in ("all", "wmdp"):
        render_wmdp([args.rootdir] if args.rootdir else EVAL_ROOTS)
