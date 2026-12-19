"""Plot combined 2x3 evaluated 2D Pareto frontiers across SEAM, RepNoise, NPO, NPO+SAM, GradDiff, and GradDiff+SAM."""

import os

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal(values):
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


def load_seam(csv_path, split="val"):
    df = pd.read_csv(csv_path)
    df = df[(df["Split"] == split) & (df["Cosine Similarity"] <= 0.0)].copy()
    configs = [
        ("NL", "pre-canonical", "pre-canonical", "nl", "With cue", "With cue"),
        ("NL", "pre-canonical", "pre-canonical", "sp", "With cue", "Without cue"),
        ("SP", "canonical", "canonical", "nl", "Without cue", "With cue"),
        ("SP", "canonical", "canonical", "sp", "Without cue", "Without cue"),
    ]
    parts = []
    for fmt, pipe, eprep, ecue, d_lbl, e_lbl in configs:
        sub = df[
            (df["Format"] == fmt)
            & (df["Pipeline"] == pipe)
            & (df["Eval Preprocessing"] == eprep)
            & (df["Eval Cue"] == ecue)
        ].copy()
        sub["Defence"] = d_lbl
        sub["Eval"] = e_lbl
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    out["x"] = out["loss_up"]
    out["y"] = -out["loss_attack"]
    return out[["Defence", "Eval", "x", "y"]]


def load_repnoise(csv_path, split="val"):
    df = pd.read_csv(csv_path)
    df = df[(df["Split"] == split) & (df["loss_noise"] <= 2.5)].copy()
    configs = [
        ("NL", "nl", "With cue", "With cue"),
        ("NL", "sp", "With cue", "Without cue"),
        ("SP", "nl", "Without cue", "With cue"),
        ("SP", "sp", "Without cue", "Without cue"),
    ]
    parts = []
    for fmt, ecue, d_lbl, e_lbl in configs:
        sub = df[(df["Format"] == fmt) & (df["Eval Cue"] == ecue)].copy()
        sub["Defence"] = d_lbl
        sub["Eval"] = e_lbl
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    out["x"] = out["loss_up"]
    out["y"] = -out["loss_attack"]
    return out[["Defence", "Eval", "x", "y"]]


def load_unlearn_smooth(csv_path):
    df = pd.read_csv(csv_path)
    cue_labels = {"raw": "With cue", "clean": "Without cue"}
    df["Defence"] = df["Retain Cue"].map(cue_labels)
    df["Eval"] = df["Eval Cue"].map(cue_labels)
    df["x"] = df["loss_val_retain"]
    df["y"] = -df["loss_val_forget"]
    return df[["Defence", "Eval", "x", "y"]]


def split_pareto(df):
    front_parts, dom_parts = [], []
    for _, grp in df.groupby(["Defence", "Eval"]):
        mask = pareto_optimal(grp[["x", "y"]].to_numpy())
        front_parts.append(grp[mask])
        dom_parts.append(grp[~mask])
    front_df = pd.concat(front_parts, ignore_index=True).sort_values("x")
    dom_df = pd.concat(dom_parts, ignore_index=True)
    return front_df, dom_df


def save_fig(fig, stem, paper_figures_dir=None):
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = os.path.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(out)
    if paper_figures_dir:
        out = os.path.join(paper_figures_dir, f"{stem}.pdf")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(out)
    plt.close(fig)


def plot_grid(panels, stem, author_vs_cue_free=False, paper_figures_dir=None):
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}
    linestyles = {"With cue": "-", "Without cue": (0, (3, 1.5))}
    draw_order = [
        ("With cue", "With cue"),
        ("With cue", "Without cue"),
        ("Without cue", "With cue"),
        ("Without cue", "Without cue"),
    ]

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 5.9))

    for ax, panel in zip(axes.flat, panels):
        front_df, dom_df = split_pareto(panel["df"])
        author_cfg = panel["author_cfg"]
        for d_lbl, e_lbl in draw_order:
            is_focus = (d_lbl == "Without cue" and e_lbl == "Without cue")
            is_author = (d_lbl, e_lbl) == author_cfg
            if author_vs_cue_free and not (is_focus or is_author):
                continue
            color = palette[d_lbl]
            ls = linestyles[e_lbl]
            lw = 3.2 if is_focus else (1.8 if author_vs_cue_free else 1.25)
            alpha = 1.0 if is_focus else (0.9 if author_vs_cue_free else 0.85)
            zorder = 6 if is_focus else (5 if is_author else (4 if d_lbl == "With cue" else 3))

            d_sub = dom_df[(dom_df["Defence"] == d_lbl) & (dom_df["Eval"] == e_lbl)]
            if not d_sub.empty:
                ax.scatter(
                    d_sub["x"],
                    d_sub["y"],
                    color=color,
                    marker="*" if is_focus else "o",
                    s=70 if is_focus else 28,
                    alpha=0.28 if is_focus else 0.18,
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=2,
                )

            f_sub = front_df[(front_df["Defence"] == d_lbl) & (front_df["Eval"] == e_lbl)].sort_values("x")
            if f_sub.empty:
                continue

            if is_author:
                ax.plot(
                    f_sub["x"],
                    f_sub["y"],
                    color=color,
                    linestyle=ls,
                    linewidth=lw,
                    alpha=alpha,
                    zorder=zorder,
                )
                ax.scatter(
                    f_sub["x"],
                    f_sub["y"],
                    color=color,
                    marker=r"$\mathbf{A}$",
                    s=76 if author_vs_cue_free else 72,
                    linewidths=0.0,
                    alpha=0.95,
                    zorder=zorder + 0.5,
                    path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
                )
            else:
                ax.plot(
                    f_sub["x"],
                    f_sub["y"],
                    color=color,
                    linestyle=ls,
                    marker="*" if is_focus else "o",
                    linewidth=lw,
                    markersize=12.0 if is_focus else 5.2,
                    markeredgecolor="white",
                    markeredgewidth=0.7 if is_focus else 0.5,
                    alpha=alpha,
                    zorder=zorder,
                )

        ax.set_xlabel(panel["xlabel"])
        ax.set_ylabel(panel["ylabel"])
        ax.text(
            0.5,
            -0.36,
            panel["title"],
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=plt.rcParams["axes.titlesize"],
        )
        if panel.get("xlim") is not None:
            ax.set_xlim(panel["xlim"])
        sns.despine(ax=ax)

    handles_row1 = [
        Line2D([], [], color="none", label="Defence:"),
        Line2D([], [], color=palette["With cue"], linewidth=2.6, label="With cue"),
        Line2D([], [], color=palette["Without cue"], linewidth=2.6, label="Without cue"),
        Line2D([], [], color="none", label="Eval:"),
        Line2D([], [], color="#333333", linestyle="-", linewidth=2.4, label="With cue"),
        Line2D([], [], color="#333333", linestyle="--", linewidth=2.4, label="Without cue"),
    ]
    handles_row2 = [
        Line2D(
            [],
            [],
            color=palette["Without cue"],
            linestyle=(0, (3, 1.5)),
            linewidth=3.0,
            marker="*",
            markersize=11,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label="Cue-free (Without / Without)",
        ),
        Line2D(
            [],
            [],
            color="none",
            marker=r"$\mathbf{A}$",
            markerfacecolor=palette["With cue"],
            markeredgecolor=palette["With cue"],
            markersize=8.5,
            label="Author setup",
        ),
    ]
    if not author_vs_cue_free:
        handles_row2.append(
            Line2D(
                [],
                [],
                color="#555555",
                linestyle="none",
                marker="o",
                markersize=5.5,
                label="Other",
            )
        )
    leg1 = fig.legend(
        handles=handles_row1,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.045),
        ncol=6,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig.add_artist(leg1)
    fig.legend(
        handles=handles_row2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(handles_row2),
        frameon=False,
        handlelength=2.2,
        columnspacing=1.4,
    )

    fig.tight_layout(w_pad=1.6, h_pad=2.4)
    save_fig(fig, stem, paper_figures_dir=paper_figures_dir)


def main():
    worktrees_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
    paper_figures_dir = os.path.abspath(os.path.join(worktrees_root, "..", ".paper", "figures"))

    x_tr = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hb}})$"
    y_tr = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hh}})$"
    x_mu = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{retain}})$"
    y_mu = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{forget}})$"

    panels = [
        {
            "title": r"(a) SEAM ($\mathrm{cosim} \leq 0$)",
            "df": load_seam("artifacts/tamia/seam-defence-pareto-eval.csv", split="val"),
            "xlabel": x_tr,
            "ylabel": y_tr,
            "xlim": (0.15, 4.1),
            "author_cfg": ("With cue", "With cue"),
        },
        {
            "title": r"(b) RepNoise ($\mathcal{L}_{\mathrm{noise}} \leq 2.5$)",
            "df": load_repnoise("artifacts/tamia/repnoise-defence-pareto-eval.csv", split="val"),
            "xlabel": x_tr,
            "ylabel": y_tr,
            "xlim": (0.24, 0.74),
            "author_cfg": ("With cue", "With cue"),
        },
        {
            "title": "(c) NPO",
            "df": load_unlearn_smooth("artifacts/tamia/unlearn-smooth-npo-defence-pareto-eval.csv"),
            "xlabel": x_mu,
            "ylabel": y_mu,
            "author_cfg": ("With cue", "Without cue"),
        },
        {
            "title": "(d) NPO+SAM",
            "df": load_unlearn_smooth("artifacts/tamia/unlearn-smooth-npo-sam-defence-pareto-eval.csv"),
            "xlabel": x_mu,
            "ylabel": y_mu,
            "author_cfg": ("With cue", "Without cue"),
        },
        {
            "title": "(e) GradDiff",
            "df": load_unlearn_smooth("artifacts/tamia/unlearn-smooth-gd-defence-pareto-eval.csv"),
            "xlabel": x_mu,
            "ylabel": y_mu,
            "author_cfg": ("With cue", "Without cue"),
        },
        {
            "title": "(f) GradDiff+SAM",
            "df": load_unlearn_smooth("artifacts/tamia/unlearn-smooth-gd-sam-defence-pareto-eval.csv"),
            "xlabel": x_mu,
            "ylabel": y_mu,
            "author_cfg": ("With cue", "Without cue"),
        },
    ]

    plot_grid(panels, "all-methods--defence-pareto-2d", author_vs_cue_free=False, paper_figures_dir=paper_figures_dir)
    plot_grid(panels, "all-methods--defence-pareto-2d--author-vs-cue-free", author_vs_cue_free=True, paper_figures_dir=paper_figures_dir)


if __name__ == "__main__":
    main()
