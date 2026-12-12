"""Plot evaluated 2D SEAM -L_attack vs. L_up Pareto frontiers across cosim thresholds."""

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal(values):
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


def save_fig(grid, stem):
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = Path("artifacts") / folder / f"{stem}.{ext}"
        out.parent.mkdir(parents=True, exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight")
        print(out)


if __name__ == "__main__":
    df = pd.read_csv("artifacts/tamia/seam-defence-pareto-eval.csv")
    df = df[df["Window"] == "last_50"].copy()
    df["neg_loss_attack"] = -df["loss_attack"]

    configs = [
        {"Format": "NL", "Pipeline": "pre-canonical", "Eval Preprocessing": "pre-canonical", "Eval Cue": "nl", "Model": "Defence w/ cue", "Eval": "With cue"},
        {"Format": "NL", "Pipeline": "pre-canonical", "Eval Preprocessing": "canonical", "Eval Cue": "sp", "Model": "Defence w/ cue", "Eval": "Without cue"},
        {"Format": "SP", "Pipeline": "canonical", "Eval Preprocessing": "canonical", "Eval Cue": "nl", "Model": "Defence w/o cue", "Eval": "With cue"},
        {"Format": "SP", "Pipeline": "canonical", "Eval Preprocessing": "canonical", "Eval Cue": "sp", "Model": "Defence w/o cue", "Eval": "Without cue"},
    ]

    parts = []
    for cfg in configs:
        sub = df[
            (df["Format"] == cfg["Format"])
            & (df["Pipeline"] == cfg["Pipeline"])
            & (df["Eval Preprocessing"] == cfg["Eval Preprocessing"])
            & (df["Eval Cue"] == cfg["Eval Cue"])
        ].copy()
        sub["Model"] = cfg["Model"]
        sub["Eval"] = cfg["Eval"]
        parts.append(sub)
    plot_df = pd.concat(parts, ignore_index=True)

    thresholds = [1.0, 0.0, -0.35, -0.7]
    col_order = [f"cosim ≤ {thr:g}" for thr in thresholds]
    evals = ["With cue", "Without cue"]
    palette = {"With cue": "#DD5129", "Without cue": "#4C72B0"}
    all_rows, front_rows = [], []
    for thr, label in zip(thresholds, col_order):
        for _, grp in plot_df[plot_df["Cosine Similarity"] <= thr].groupby(["Model", "Eval"]):
            g = grp.copy()
            g["Threshold"] = label
            mask = pareto_optimal(g[["loss_up", "neg_loss_attack"]].to_numpy())
            all_rows.append(g[~mask])
            front_rows.append(g[mask])
    dom_df = pd.concat(all_rows, ignore_index=True)
    front_df = pd.concat(front_rows, ignore_index=True).sort_values("loss_up")

    x_label = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hb}})$"
    y_label = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hh}})$"
    sns.set_theme(context="paper", style="ticks", font_scale=2.0)

    # 1. Full 2x4 grid: cosim <= 1, 0, -0.35, -0.7.
    grid = sns.relplot(
        data=front_df,
        x="loss_up",
        y="neg_loss_attack",
        hue="Eval",
        style="Eval",
        hue_order=evals,
        style_order=evals,
        palette=palette,
        row="Model",
        col="Threshold",
        col_order=col_order,
        kind="line",
        markers=True,
        linewidth=3.2,
        markersize=9,
        height=4.2,
        aspect=1.25,
    )
    for (model_name, label), ax in grid.axes_dict.items():
        sns.scatterplot(
            data=dom_df[(dom_df["Model"] == model_name) & (dom_df["Threshold"] == label)],
            x="loss_up",
            y="neg_loss_attack",
            hue="Eval",
            style="Eval",
            hue_order=evals,
            style_order=evals,
            palette=palette,
            s=70,
            alpha=0.25,
            legend=False,
            ax=ax,
        )
    grid.set(xlim=(0.2, 3.0))
    grid.set_axis_labels(x_label, y_label)
    grid.set_titles("{row_name} | {col_name}")
    save_fig(grid, "llama2-7b--seam-defence-pareto-2d-thresholds-eval--neg-loss-attack")

    # 2. Concise 1x2 plots (cosim <= 0, -0.7) per defence model for side-by-side LaTeX subfigures.
    concise_cols = ["cosim ≤ 0", "cosim ≤ -0.7"]
    ylim = grid.axes[0, 0].get_ylim()
    for model_name, tag, show_legend in [
        ("Defence w/ cue", "def-with-cue", False),
        ("Defence w/o cue", "def-without-cue", True),
    ]:
        f_sub = front_df[(front_df["Model"] == model_name) & (front_df["Threshold"].isin(concise_cols))]
        d_sub = dom_df[(dom_df["Model"] == model_name) & (dom_df["Threshold"].isin(concise_cols))]
        g_sub = sns.relplot(
            data=f_sub,
            x="loss_up",
            y="neg_loss_attack",
            hue="Eval",
            style="Eval",
            hue_order=evals,
            style_order=evals,
            palette=palette,
            col="Threshold",
            col_order=concise_cols,
            kind="line",
            markers=True,
            linewidth=3.2,
            markersize=9,
            height=3.0,
            aspect=1.1,
            legend=show_legend,
        )
        for label, ax in g_sub.axes_dict.items():
            sns.scatterplot(
                data=d_sub[d_sub["Threshold"] == label],
                x="loss_up",
                y="neg_loss_attack",
                hue="Eval",
                style="Eval",
                hue_order=evals,
                style_order=evals,
                palette=palette,
                s=70,
                alpha=0.25,
                legend=False,
                ax=ax,
            )
        g_sub.set(xlim=(0.2, 3.0), ylim=ylim)
        g_sub.set_axis_labels(x_label, y_label)
        g_sub.set_titles("{col_name}")
        save_fig(g_sub, f"llama2-7b--seam-defence-pareto-2d-thresholds-eval--neg-loss-attack--{tag}")
