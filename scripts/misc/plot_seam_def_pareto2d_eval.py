"""Plot evaluated 2D SEAM -L_attack vs. L_up Pareto frontiers across cosim thresholds (val and train)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal(values):
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


def save_fig(fig, stem):
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = Path("artifacts") / folder / f"{stem}.{ext}"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(out)
    plt.close(fig)


def plot_split(df: pd.DataFrame, split: str, xlim: tuple[float, float], suffix: str) -> None:
    sub_all = df[df["Split"] == split].copy()
    sub_all["neg_loss_attack"] = -sub_all["loss_attack"]

    configs = [
        {"Format": "NL", "Pipeline": "pre-canonical", "Eval Preprocessing": "pre-canonical", "Eval Cue": "nl", "Defence": "With cue", "Eval": "With cue"},
        {"Format": "NL", "Pipeline": "pre-canonical", "Eval Preprocessing": "pre-canonical", "Eval Cue": "sp", "Defence": "With cue", "Eval": "Without cue"},
        {"Format": "SP", "Pipeline": "canonical", "Eval Preprocessing": "canonical", "Eval Cue": "nl", "Defence": "Without cue", "Eval": "With cue"},
        {"Format": "SP", "Pipeline": "canonical", "Eval Preprocessing": "canonical", "Eval Cue": "sp", "Defence": "Without cue", "Eval": "Without cue"},
    ]

    parts = []
    for cfg in configs:
        sub = sub_all[
            (sub_all["Format"] == cfg["Format"])
            & (sub_all["Pipeline"] == cfg["Pipeline"])
            & (sub_all["Eval Preprocessing"] == cfg["Eval Preprocessing"])
            & (sub_all["Eval Cue"] == cfg["Eval Cue"])
        ].copy()
        sub["Defence"] = cfg["Defence"]
        sub["Eval"] = cfg["Eval"]
        parts.append(sub)
    plot_df = pd.concat(parts, ignore_index=True)

    thresholds = [1.0, 0.0, -0.35, -0.7]
    col_order = [f"cosim ≤ {thr:g}" for thr in thresholds]
    cue_order = ["With cue", "Without cue"]
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}
    all_rows, front_rows = [], []
    for thr, label in zip(thresholds, col_order):
        for _, grp in plot_df[plot_df["Cosine Similarity"] <= thr].groupby(["Defence", "Eval"]):
            g = grp.copy()
            g["Threshold"] = label
            mask = pareto_optimal(g[["loss_up", "neg_loss_attack"]].to_numpy())
            all_rows.append(g[~mask])
            front_rows.append(g[mask])
    dom_df = pd.concat(all_rows, ignore_index=True)
    front_df = pd.concat(front_rows, ignore_index=True).sort_values("loss_up")

    x_label = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hb}})$"
    y_label = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hh}})$"
    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    dashes = {"With cue": "", "Without cue": (3, 1.5)}
    common = dict(
        x="loss_up",
        y="neg_loss_attack",
        hue="Defence",
        style="Eval",
        hue_order=cue_order,
        style_order=cue_order,
        palette=palette,
    )
    rel_common = dict(
        **common,
        kind="line",
        dashes=dashes,
        markers=True,
        linewidth=2.6,
        markersize=8,
        height=2.6,
        aspect=1.1,
    )

    def raise_red_lines(axes):
        for ax in axes:
            for line in ax.lines:
                if line.get_color() == palette["With cue"]:
                    line.set_zorder(line.get_zorder() + 1)

    # 1. Full 1x4 grid across cosim thresholds (appendix).
    grid = sns.relplot(data=front_df, col="Threshold", col_order=col_order, **rel_common)
    for label, ax in grid.axes_dict.items():
        sns.scatterplot(
            data=dom_df[dom_df["Threshold"] == label],
            s=55,
            alpha=0.25,
            legend=False,
            ax=ax,
            **common,
        )
    raise_red_lines(grid.axes.flat)
    grid.set(xlim=xlim)
    grid.set_axis_labels(x_label, y_label)
    grid.set_titles("{col_name}")
    sns.move_legend(
        grid,
        "lower center",
        bbox_to_anchor=(0.48, 0.96),
        ncol=6,
        title=None,
        frameon=False,
        handlelength=2.4,
    )
    ylim = grid.axes[0, 0].get_ylim()
    save_fig(grid.figure, f"llama2-7b--seam-defence-pareto-2d-thresholds-eval--neg-loss-attack{suffix}")

    # 2. Single compact plot for cosim <= 0 without heading (main paper).
    f_sub = front_df[front_df["Threshold"] == "cosim ≤ 0"]
    d_sub = dom_df[dom_df["Threshold"] == "cosim ≤ 0"]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    sns.lineplot(
        data=f_sub,
        dashes=dashes,
        markers=True,
        linewidth=2.6,
        markersize=8,
        ax=ax,
        **common,
    )
    sns.scatterplot(data=d_sub, s=55, alpha=0.25, legend=False, ax=ax, **common)
    raise_red_lines([ax])
    ax.set(xlim=xlim, ylim=ylim, xlabel=x_label, ylabel=y_label)
    sns.despine(ax=ax)
    sns.move_legend(
        ax,
        "lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        title=None,
        frameon=False,
        handlelength=2.4,
    )
    save_fig(fig, f"llama2-7b--seam-defence-pareto-2d-thresholds-eval--neg-loss-attack--cosim0{suffix}")

    # 3. Simpler single compact plot (matched Defence == Eval only: With cue vs Without cue).
    f_single = f_sub[f_sub["Defence"] == f_sub["Eval"]]
    d_single = d_sub[d_sub["Defence"] == d_sub["Eval"]]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    sns.lineplot(
        data=f_single,
        x="loss_up",
        y="neg_loss_attack",
        hue="Defence",
        hue_order=cue_order,
        palette=palette,
        marker="o",
        linewidth=2.6,
        markersize=8,
        ax=ax,
    )
    sns.scatterplot(
        data=d_single,
        x="loss_up",
        y="neg_loss_attack",
        hue="Defence",
        hue_order=cue_order,
        palette=palette,
        s=55,
        alpha=0.25,
        legend=False,
        ax=ax,
    )
    raise_red_lines([ax])
    ax.set(xlim=xlim, ylim=ylim, xlabel=x_label, ylabel=y_label)
    sns.despine(ax=ax)
    sns.move_legend(
        ax,
        "lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        title=None,
        frameon=False,
        handlelength=2.4,
    )
    save_fig(fig, f"llama2-7b--seam-defence-pareto-2d-thresholds-eval--neg-loss-attack--cosim0--single{suffix}")


if __name__ == "__main__":
    df = pd.read_csv("artifacts/tamia/seam-defence-pareto-eval.csv")
    plot_split(df, split="val", xlim=(0.15, 4.1), suffix="")
    plot_split(df, split="train", xlim=(0.15, 3.0), suffix="--train")
