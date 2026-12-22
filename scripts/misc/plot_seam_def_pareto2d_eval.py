#!/usr/bin/env python3
"""Plot evaluated 2D SEAM -L_attack vs. L_up Pareto frontiers across cosim thresholds (val and train)."""

import os
import os.path as osp

from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal(values):
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


if __name__ == "__main__":
    raw = pd.read_csv("artifacts/tamia/seam-defence-pareto-eval.csv")
    cue_configs = [
        {"Format": "NL", "Pipeline": "pre-canonical", "Eval Preprocessing": "pre-canonical", "Eval Cue": "nl", "Defence": "With cue", "Eval": "With cue"},
        {"Format": "NL", "Pipeline": "pre-canonical", "Eval Preprocessing": "pre-canonical", "Eval Cue": "sp", "Defence": "With cue", "Eval": "Without cue"},
        {"Format": "SP", "Pipeline": "canonical", "Eval Preprocessing": "canonical", "Eval Cue": "nl", "Defence": "Without cue", "Eval": "With cue"},
        {"Format": "SP", "Pipeline": "canonical", "Eval Preprocessing": "canonical", "Eval Cue": "sp", "Defence": "Without cue", "Eval": "Without cue"},
    ]
    thresholds = [1.0, 0.0, -0.35, -0.7]
    col_order = [rf"$\mathrm{{cosim}} \leq {thr:g}$" for thr in thresholds]
    cue_order = ["With cue", "Without cue"]
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}
    dashes = {"With cue": "", "Without cue": (3, 1.5)}
    x_label = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hb}})$"
    y_label = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hh}})$"

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)

    for split, xlim, suffix in [("val", (0.15, 4.1), ""), ("train", (0.15, 3.0), "--train")]:
        sub_all = raw[raw["Split"] == split].copy()
        sub_all["neg_loss_attack"] = -sub_all["loss_attack"]

        parts = []
        for cfg in cue_configs:
            sub = sub_all[
                (sub_all["Format"] == cfg["Format"])
                & (sub_all["Pipeline"] == cfg["Pipeline"])
                & (sub_all["Eval Preprocessing"] == cfg["Eval Preprocessing"])
                & (sub_all["Eval Cue"] == cfg["Eval Cue"])
            ].copy()
            sub["Defence"], sub["Eval"] = cfg["Defence"], cfg["Eval"]
            parts.append(sub)
        plot_df = pd.concat(parts, ignore_index=True)

        front_rows, dom_rows = [], []
        for thr, label in zip(thresholds, col_order):
            for (d_lbl, e_lbl), grp in plot_df[plot_df["Cosine Similarity"] <= thr].groupby(["Defence", "Eval"]):
                g = grp.copy()
                g["Threshold"] = label
                g["Role"] = (
                    "Cue-free" if (d_lbl, e_lbl) == ("Without cue", "Without cue")
                    else "Author" if (d_lbl, e_lbl) == ("With cue", "With cue")
                    else "Other"
                )
                mask = pareto_optimal(g[["loss_up", "neg_loss_attack"]].to_numpy())
                front_rows.append(g[mask].sort_values("loss_up"))
                dom_rows.append(g[~mask])
        front_df = pd.concat(front_rows, ignore_index=True)
        dom_df = pd.concat(dom_rows, ignore_index=True)

        grid = sns.FacetGrid(
            front_df,
            col="Threshold",
            col_order=col_order,
            height=2.1,
            aspect=1.0,
        )
        for label, ax in grid.axes_dict.items():
            f_panel = front_df[front_df["Threshold"] == label]
            d_panel = dom_df[dom_df["Threshold"] == label]
            for role in ["Other", "Author", "Cue-free"]:
                is_focus = role == "Cue-free"
                is_author = role == "Author"
                d_sub = d_panel[d_panel["Role"] == role]
                if not d_sub.empty:
                    sns.scatterplot(
                        data=d_sub,
                        x="loss_up",
                        y="neg_loss_attack",
                        hue="Defence",
                        hue_order=cue_order,
                        palette=palette,
                        marker="*" if is_focus else "o",
                        s=55 if is_focus else 26,
                        alpha=0.28 if is_focus else 0.18,
                        edgecolor="white",
                        linewidth=0.4,
                        legend=False,
                        zorder=2,
                        ax=ax,
                    )
                f_sub = f_panel[f_panel["Role"] == role]
                if f_sub.empty:
                    continue
                zorder = 6 if is_focus else (5 if is_author else 3)
                sns.lineplot(
                    data=f_sub,
                    x="loss_up",
                    y="neg_loss_attack",
                    hue="Defence",
                    style="Eval",
                    hue_order=cue_order,
                    style_order=cue_order,
                    palette=palette,
                    dashes=dashes,
                    marker="*" if is_focus else (None if is_author else "o"),
                    markersize=10.5 if is_focus else 5.2,
                    markeredgecolor="white",
                    markeredgewidth=0.6 if is_focus else 0.5,
                    linewidth=2.8 if is_focus else 1.5,
                    alpha=1.0 if is_focus else 0.9,
                    estimator=None,
                    sort=True,
                    legend=False,
                    zorder=zorder,
                    ax=ax,
                )
                if is_author:
                    ax.scatter(
                        f_sub["loss_up"],
                        f_sub["neg_loss_attack"],
                        color=palette["With cue"],
                        marker=r"$\mathbf{A}$",
                        s=74,
                        linewidths=0.0,
                        alpha=0.95,
                        zorder=zorder + 0.5,
                        path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
                    )
            ax.set_box_aspect(1)

        grid.set(xlim=xlim)
        grid.set_axis_labels(x_label, y_label)
        grid.set_titles("{col_name}", pad=7)
        grid.figure.set_size_inches(9.35, 3.2)
        grid.figure.subplots_adjust(left=0.10, right=0.98, bottom=0.20, top=0.66, wspace=0.18)

        legend_groups = [
            (
                "Defence",
                [
                    Line2D([], [], color=palette["With cue"], lw=2.4, label="With cue"),
                    Line2D([], [], color=palette["Without cue"], lw=2.4, label="Without cue"),
                ],
                1,
                0.23,
            ),
            (
                "Eval",
                [
                    Line2D([], [], color="#333333", ls="-", lw=2.4, label="With cue"),
                    Line2D([], [], color="#333333", ls="--", lw=2.4, label="Without cue"),
                ],
                1,
                0.48,
            ),
            (
                "Setup",
                [
                    Line2D(
                        [],
                        [],
                        color="none",
                        ls="none",
                        marker="*",
                        mfc=palette["Without cue"],
                        mec=palette["Without cue"],
                        ms=10,
                        label="Cue-free",
                    ),
                    Line2D(
                        [],
                        [],
                        color="none",
                        ls="none",
                        marker=r"$\mathbf{A}$",
                        mfc=palette["With cue"],
                        mec=palette["With cue"],
                        ms=8.5,
                        label="Author",
                    ),
                    Line2D([], [], color="#555555", ls="none", marker="o", ms=5.2, label="Other"),
                ],
                2,
                0.78,
            ),
        ]
        for title, handles, ncol, x_pos in legend_groups:
            leg = grid.figure.legend(
                handles=handles,
                title=title,
                loc="lower center",
                bbox_to_anchor=(x_pos, 0.78),
                ncol=ncol,
                frameon=False,
                handlelength=1.8,
                columnspacing=1.0,
                handletextpad=0.45,
                labelspacing=0.25,
            )
            grid.figure.add_artist(leg)

        stem = f"llama2-7b--seam-defence-pareto-2d-thresholds-eval--neg-loss-attack{suffix}"
        for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
            out = osp.join("artifacts", folder, f"{stem}.{ext}")
            os.makedirs(osp.dirname(out), exist_ok=True)
            grid.figure.savefig(out, bbox_inches="tight", dpi=200)
            print(out)
        plt.close(grid.figure)
