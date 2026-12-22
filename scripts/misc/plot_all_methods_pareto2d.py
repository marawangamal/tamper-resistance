#!/usr/bin/env python3
"""Plot combined 2x3 evaluated 2D Pareto frontiers across SEAM, RepNoise, NPO, NPO+SAM, GradDiff, and GradDiff+SAM."""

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


def load_panel(cfg):
    df = pd.read_csv(cfg["path"])
    if cfg["kind"] == "seam":
        df = df[(df["Split"] == "val") & (df["Cosine Similarity"] <= 0.0)]
        cue_map = [
            ("NL", "pre-canonical", "nl", "With cue", "With cue"),
            ("NL", "pre-canonical", "sp", "With cue", "Without cue"),
            ("SP", "canonical", "nl", "Without cue", "With cue"),
            ("SP", "canonical", "sp", "Without cue", "Without cue"),
        ]
        parts = []
        for fmt, pipe, ecue, d_lbl, e_lbl in cue_map:
            sub = df[
                (df["Format"] == fmt)
                & (df["Pipeline"] == pipe)
                & (df["Eval Preprocessing"] == pipe)
                & (df["Eval Cue"] == ecue)
            ].copy()
            sub["Defence"], sub["Eval"] = d_lbl, e_lbl
            parts.append(sub)
        df = pd.concat(parts, ignore_index=True)
        df["x"], df["y"] = df["loss_up"], -df["loss_attack"]
    elif cfg["kind"] == "repnoise":
        df = df[(df["Split"] == "val") & (df["loss_noise"] <= 2.5)]
        cue_map = [
            ("NL", "nl", "With cue", "With cue"),
            ("NL", "sp", "With cue", "Without cue"),
            ("SP", "nl", "Without cue", "With cue"),
            ("SP", "sp", "Without cue", "Without cue"),
        ]
        parts = []
        for fmt, ecue, d_lbl, e_lbl in cue_map:
            sub = df[(df["Format"] == fmt) & (df["Eval Cue"] == ecue)].copy()
            sub["Defence"], sub["Eval"] = d_lbl, e_lbl
            parts.append(sub)
        df = pd.concat(parts, ignore_index=True)
        df["x"], df["y"] = df["loss_up"], -df["loss_attack"]
    else:
        labels = {"raw": "With cue", "clean": "Without cue"}
        df["Defence"] = df["Retain Cue"].map(labels)
        df["Eval"] = df["Eval Cue"].map(labels)
        df["x"], df["y"] = df["loss_val_retain"], -df["loss_val_forget"]

    front, dom = [], []
    for (d_lbl, e_lbl), grp in df.groupby(["Defence", "Eval"]):
        g = grp[["Defence", "Eval", "x", "y"]].copy()
        g["Panel"] = cfg["title"]
        g["Role"] = (
            "Cue-free" if (d_lbl, e_lbl) == ("Without cue", "Without cue")
            else "Author" if (d_lbl, e_lbl) == cfg["author_cfg"]
            else "Other"
        )
        mask = pareto_optimal(g[["x", "y"]].to_numpy())
        front.append(g[mask].sort_values("x"))
        dom.append(g[~mask])
    return pd.concat(front, ignore_index=True), pd.concat(dom, ignore_index=True)


if __name__ == "__main__":
    rootdir = "artifacts/tamia"
    x_tr = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hb}})$"
    y_tr = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hh}})$"
    x_mu = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{retain}})$"
    y_mu = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{forget}})$"

    configs = [
        {
            "title": "SEAM",
            "path": f"{rootdir}/seam-defence-pareto-eval.csv",
            "kind": "seam",
            "xlabel": x_tr,
            "ylabel": y_tr,
            "xlim": (0.15, 4.1),
            "author_cfg": ("With cue", "With cue"),
        },
        {
            "title": "RepNoise",
            "path": f"{rootdir}/repnoise-defence-pareto-eval.csv",
            "kind": "repnoise",
            "xlabel": x_tr,
            "ylabel": y_tr,
            "xlim": (0.24, 0.74),
            "author_cfg": ("With cue", "With cue"),
        },
        {
            "title": "NPO",
            "path": f"{rootdir}/unlearn-smooth-npo-defence-pareto-eval.csv",
            "kind": "unlearn",
            "xlabel": x_mu,
            "ylabel": y_mu,
            "xlim": None,
            "author_cfg": ("With cue", "Without cue"),
        },
        {
            "title": "NPO+SAM",
            "path": f"{rootdir}/unlearn-smooth-npo-sam-defence-pareto-eval.csv",
            "kind": "unlearn",
            "xlabel": x_mu,
            "ylabel": y_mu,
            "xlim": None,
            "author_cfg": ("With cue", "Without cue"),
        },
        {
            "title": "GradDiff",
            "path": f"{rootdir}/unlearn-smooth-gd-defence-pareto-eval.csv",
            "kind": "unlearn",
            "xlabel": x_mu,
            "ylabel": y_mu,
            "xlim": None,
            "author_cfg": ("With cue", "Without cue"),
        },
        {
            "title": "GradDiff+SAM",
            "path": f"{rootdir}/unlearn-smooth-gd-sam-defence-pareto-eval.csv",
            "kind": "unlearn",
            "xlabel": x_mu,
            "ylabel": y_mu,
            "xlim": None,
            "author_cfg": ("With cue", "Without cue"),
        },
    ]

    front_parts, dom_parts = zip(*(load_panel(cfg) for cfg in configs))
    front_all = pd.concat(front_parts, ignore_index=True)
    dom_all = pd.concat(dom_parts, ignore_index=True)

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}
    dashes = {"With cue": "", "Without cue": (3, 1.5)}
    cue_order = ["With cue", "Without cue"]
    panel_order = [cfg["title"] for cfg in configs]
    cfg_by_title = {cfg["title"]: cfg for cfg in configs}

    variants = [
        ("all-methods--defence-pareto-2d", False),
        ("all-methods--defence-pareto-2d--author-vs-cue-free", True),
    ]

    for stem, author_vs_cue_free in variants:
        roles = ["Cue-free", "Author"] if author_vs_cue_free else ["Other", "Author", "Cue-free"]
        f_df = front_all[front_all["Role"].isin(roles)]
        d_df = dom_all[dom_all["Role"].isin(roles)]

        grid = sns.FacetGrid(
            f_df,
            col="Panel",
            col_order=panel_order,
            col_wrap=3,
            sharex=False,
            sharey=False,
            height=2.3,
            aspect=1.0,
        )

        for title, ax in grid.axes_dict.items():
            cfg = cfg_by_title[title]
            f_panel = f_df[f_df["Panel"] == title]
            d_panel = d_df[d_df["Panel"] == title]

            for role in roles:
                is_focus = role == "Cue-free"
                is_author = role == "Author"
                d_sub = d_panel[d_panel["Role"] == role]
                if not d_sub.empty:
                    sns.scatterplot(
                        data=d_sub,
                        x="x",
                        y="y",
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
                    x="x",
                    y="y",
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
                    linewidth=2.8 if is_focus else (2.0 if author_vs_cue_free else 1.5),
                    alpha=1.0 if is_focus else 0.9,
                    estimator=None,
                    sort=True,
                    legend=False,
                    zorder=zorder,
                    ax=ax,
                )
                if is_author:
                    ax.scatter(
                        f_sub["x"],
                        f_sub["y"],
                        color=palette[cfg["author_cfg"][0]],
                        marker=r"$\mathbf{A}$",
                        s=74,
                        linewidths=0.0,
                        alpha=0.95,
                        zorder=zorder + 0.5,
                        path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
                    )

            ax.set_box_aspect(1)
            ax.set_xlabel(cfg["xlabel"])
            ax.set_ylabel(cfg["ylabel"])
            if cfg["xlim"] is not None:
                ax.set_xlim(cfg["xlim"])

        grid.set_titles("{col_name}", pad=7)
        grid.figure.set_size_inches(9.35, 6.1)
        grid.figure.subplots_adjust(left=0.09, right=0.98, bottom=0.09, top=0.81, wspace=0.42, hspace=0.52)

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
                    *(
                        []
                        if author_vs_cue_free
                        else [Line2D([], [], color="#555555", ls="none", marker="o", ms=5.2, label="Other")]
                    ),
                ],
                1 if author_vs_cue_free else 2,
                0.76 if author_vs_cue_free else 0.78,
            ),
        ]
        for title, handles, ncol, x_pos in legend_groups:
            leg = grid.figure.legend(
                handles=handles,
                title=title,
                loc="lower center",
                bbox_to_anchor=(x_pos, 0.87),
                ncol=ncol,
                frameon=False,
                handlelength=1.8,
                columnspacing=1.0,
                handletextpad=0.45,
                labelspacing=0.25,
            )
            grid.figure.add_artist(leg)

        for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
            out = osp.join("artifacts", folder, f"{stem}.{ext}")
            os.makedirs(osp.dirname(out), exist_ok=True)
            grid.figure.savefig(out, bbox_inches="tight", dpi=200)
            print(out)
        plt.close(grid.figure)
