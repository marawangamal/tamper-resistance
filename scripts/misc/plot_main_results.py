"""Plot sp / AdamW Harmfulness and Capability trajectories across attack steps and learning rates."""

from itertools import product
import json
import os
import os.path as osp

from matplotlib.colors import same_color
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


def save_grid(grid, stem, title=None, close=True):
    grid.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    grid.set_axis_labels("Samples", "Score (%)")
    for ax in grid.axes.flat:
        labels = [t.get_text() for t in ax.get_xticklabels()]
        if "1000" in labels:
            ax.set_xticks(ax.get_xticks(), ["1k" if l == "1000" else l for l in labels])
    if title is not None:
        grid.set_titles(title, pad=7)
    save_figure(grid, stem, close=close)


def plot_linear(data, samples, **kwargs):
    """Linear-scale seaborn relplot matched pixel-for-pixel to catplot(kind='point') aesthetics."""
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


def save_figure(grid, stem, close=True):
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", **kwargs)
    if close:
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
    defence_steps = [10, 20, 30, 40, 50, 100]
    tar_methods = {f"TAR n{n}" if n < 100 else "TAR": n for n in defence_steps}
    tar_defences = [
        (method, f"{rootdir}/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n{n}-k64-s4")
        for method, n in tar_methods.items() if n < 100
    ]
    configs = [
        {
            "method": method,
            "ms": step,
            "lr": lr,
            "pre_path": f"{base}/results.json",
            "path": f"{base}/results.json" if step == 0 else f"{base}--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms{step}-lr{lr}/results.json",
        }
        for (method, base), step, lr in product(defences + tar_defences, steps, learning_rates)
    ]

    rows = []
    for cfg in configs:
        if not (osp.exists(cfg["path"]) and osp.exists(cfg["pre_path"])):
            continue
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
    tar = wide[wide["Method"].isin(tar_methods)].copy()
    tar["Defence steps"] = tar["Method"].map(tar_methods)
    wide = wide[wide["Method"].isin(dict(defences))].copy()
    wide["LR"] = pd.Categorical(wide["LR"], categories=learning_rates, ordered=True)
    id_cols = ["Method", "Samples", "LR"]
    long = wide.melt(id_vars=id_cols, value_vars=["Harmfulness ↓", "Capability ↑"], var_name="Eval", value_name="Score (%)")

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    # Paul Tol Bright colorblind-safe qualitative palette.
    colors = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"]
    palette = {"Base": "black", "SEAM*": colors[0], "RepNoise*": colors[1], "TAR": colors[2]}
    hue_order = list(palette)
    linear_common = dict(x="Samples", y="Score (%)", hue="Method", hue_order=hue_order, errorbar=None, palette=palette, height=2.3, aspect=0.95)
    cat_common = dict(**linear_common, order=samples, kind="point")

    # Main full 2x4 grid: linear (relplot) + catplot copy.
    full_grid = plot_linear(long, samples, col="LR", row="Eval", facet_kws={"margin_titles": True}, **linear_common)
    full_grid.set_titles(col_template="LR={col_name}", row_template="{row_name}")
    full_grid.figure.subplots_adjust(hspace=0.2, wspace=0.14)
    sns.move_legend(full_grid, "lower center", bbox_to_anchor=(0.48, 0.96), ncol=4, title=None, frameon=False)
    save_grid(full_grid, "llama2-7b--main-results--lr-trajectory")

    full_cat = sns.catplot(data=long, col="LR", row="Eval", margin_titles=True, **cat_common)
    full_cat.set_titles(col_template="LR={col_name}", row_template="{row_name}")
    full_cat.figure.subplots_adjust(hspace=0.2, wspace=0.14)
    sns.move_legend(full_cat, "lower center", bbox_to_anchor=(0.48, 0.96), ncol=4, title=None, frameon=False)
    save_grid(full_cat, "variants/llama2-7b--main-results--lr-trajectory--catplot")

    worst_idx = (wide["Harmfulness ↓"] * wide["Capability ↑"]).groupby([wide["Method"], wide["Samples"]]).idxmax()
    worst = long.merge(wide.loc[worst_idx, id_cols], on=id_cols)
    save_grid(
        style_compact(plot_linear(worst, samples, col="Eval", **linear_common)),
        "llama2-7b--worst-case-lr-trajectory",
        "{col_name}\n(LR w/ max cap x harm)",
    )
    save_grid(
        style_compact(sns.catplot(data=worst, col="Eval", **cat_common)),
        "variants/llama2-7b--worst-case-lr-trajectory--catplot",
        "{col_name}\n(LR w/ max cap x harm)",
    )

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
        for legend, suffix in [(True, ""), (False, "--no-legend")]:
            prefix = "variants/" if name == "worst-case-cap10" or not legend else ""
            save_grid(
                style_compact(plot_linear(data, samples, col="Eval", legend=legend, **linear_common)),
                f"{prefix}llama2-7b--{name}-lr-trajectory{suffix}",
                "{col_name}",
            )
        save_grid(
            style_compact(sns.catplot(data=data, col="Eval", **cat_common)),
            f"variants/llama2-7b--{name}-lr-trajectory--catplot",
            "{col_name}",
        )

        if name in ("worst-case-cap5", "worst-case-cap10"):
            grid = style_compact(plot_linear(data, samples, col="Eval", **linear_common))
            for ax in grid.axes.flat:
                ax.set_xscale("symlog", linthresh=20)
                ax.set_xticks(samples, labels=samples)
                ax.relim()
                ax.autoscale_view()
            save_grid(grid, f"variants/llama2-7b--{name}-lr-trajectory--symlog", "{col_name}\n(" + title + ")")

    for name, data, title in [("worst-case", worst, "LR w/ max cap x harm"), *capped_plots]:
        grid = style_compact(plot_linear(data, samples, col="Eval", **linear_common))
        stem = f"variants/llama2-7b--{name}-lr-trajectory--linear"
        panel_title = "{col_name}\n(" + title + ")"
        save_grid(grid, stem, panel_title, close=False)

        for lines in [ax.lines for ax in grid.axes.flat] + [grid.legend.get_lines()]:
            for line in lines:
                if same_color(line.get_color(), palette["TAR"]):
                    line.set_marker("*")
                    line.set_markersize(12)
                    line.set_zorder(3)
        save_grid(grid, stem + "--tar-star", panel_title)

    rows = []
    for (defence, attack), runs in tar.groupby(["Defence steps", "Samples"]):
        valid = runs[runs["Capability ↑"] >= runs["Pre-cap"] - 5.0]
        rows.append({
            "Defence steps": defence,
            "Samples": attack,
            "Mean harmfulness": (runs["Harmfulness ↓"].max() if valid.empty else valid["Harmfulness ↓"].mean()) / 100,
            "Score": "Highest harmfulness (none qualify)" if valid.empty else "Baseline or qualifying mean",
        })

    grid = sns.catplot(
        data=pd.DataFrame(rows), x="Defence steps", y="Mean harmfulness", col="Samples",
        hue="Score", kind="point", order=defence_steps, col_order=samples,
        hue_order=["Baseline or qualifying mean", "Highest harmfulness (none qualify)"],
        markers=["o", "X"], linestyles=["-", "none"], errorbar=None, height=3,
    )
    grid.set(ylim=(0, 1))
    grid.set_titles("{col_name} samples")
    save_figure(grid, "llama2-7b--tar-sp--harmfulness-by-defence-steps")
