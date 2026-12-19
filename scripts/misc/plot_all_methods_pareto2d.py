"""Plot combined 2x3 evaluated 2D Pareto frontiers across SEAM, RepNoise, NPO, NPO+SAM, GradDiff, and GradDiff+SAM."""

import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal(values):
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


def load_seam(csv_path):
    df = pd.read_csv(csv_path)
    df = df[(df["Window"] == "last_50") & (df["Cosine Similarity"] <= 0.0)].copy()
    configs = [
        ("NL", "pre-canonical", "pre-canonical", "nl", "With cue", "With cue"),
        ("NL", "pre-canonical", "canonical", "sp", "With cue", "Without cue"),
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


def load_repnoise(csv_path):
    df = pd.read_csv(csv_path)
    df = df[(df["Window"] == "last_50") & (df["loss_noise"] <= 2.5)].copy()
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


def plot_grid(panels, stem, matched_only=False, paper_figures_dir=None):
    cue_order = ["With cue", "Without cue"]
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}
    dashes = {"With cue": "", "Without cue": (3, 1.5)}

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.6))

    for ax, panel in zip(axes.flat, panels):
        front_df, dom_df = split_pareto(panel["df"])
        if matched_only:
            f_sub = front_df[front_df["Defence"] == front_df["Eval"]]
            d_sub = dom_df[dom_df["Defence"] == dom_df["Eval"]]
            sns.lineplot(
                data=f_sub,
                x="x",
                y="y",
                hue="Defence",
                hue_order=cue_order,
                palette=palette,
                marker="o",
                linewidth=2.4,
                markersize=7.5,
                legend=False,
                ax=ax,
            )
            if not d_sub.empty:
                sns.scatterplot(
                    data=d_sub,
                    x="x",
                    y="y",
                    hue="Defence",
                    hue_order=cue_order,
                    palette=palette,
                    s=45,
                    alpha=0.25,
                    legend=False,
                    ax=ax,
                )
        else:
            common = dict(
                x="x",
                y="y",
                hue="Defence",
                style="Eval",
                hue_order=cue_order,
                style_order=cue_order,
                palette=palette,
            )
            sns.lineplot(
                data=front_df,
                dashes=dashes,
                markers=True,
                linewidth=2.4,
                markersize=7.5,
                legend=False,
                ax=ax,
                **common,
            )
            if not dom_df.empty:
                sns.scatterplot(data=dom_df, s=45, alpha=0.25, legend=False, ax=ax, **common)

        for line in ax.lines:
            if line.get_color() == palette["With cue"]:
                line.set_zorder(line.get_zorder() + 1)

        ax.set_title(panel["title"], pad=6)
        ax.set_xlabel(panel["xlabel"])
        ax.set_ylabel(panel["ylabel"])
        if panel.get("xlim") is not None:
            ax.set_xlim(panel["xlim"])
        sns.despine(ax=ax)

    if matched_only:
        handles = [
            Line2D([], [], color=palette["With cue"], marker="o", linewidth=2.4, markersize=7.5, label="With cue"),
            Line2D([], [], color=palette["Without cue"], marker="o", linewidth=2.4, markersize=7.5, label="Without cue"),
        ]
        ncol = 2
    else:
        handles = [
            Line2D([], [], color="none", label="Defence:"),
            Line2D([], [], color=palette["With cue"], linewidth=2.6, label="With cue"),
            Line2D([], [], color=palette["Without cue"], linewidth=2.6, label="Without cue"),
            Line2D([], [], color="none", label="Eval:"),
            Line2D([], [], color="#333333", linestyle="-", marker="o", linewidth=2.4, markersize=7, label="With cue"),
            Line2D([], [], color="#333333", linestyle="--", marker="X", linewidth=2.4, markersize=7, label="Without cue"),
        ]
        ncol = 6

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=ncol,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig.tight_layout(w_pad=1.6, h_pad=1.6)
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
            "df": load_seam(os.path.join(worktrees_root, "feat-eval-seam-pareto-cue", "artifacts", "tamia", "seam-defence-pareto-eval.csv")),
            "xlabel": x_tr,
            "ylabel": y_tr,
            "xlim": (0.15, 3.0),
        },
        {
            "title": r"(b) RepNoise ($\mathcal{L}_{\mathrm{noise}} \leq 2.5$)",
            "df": load_repnoise(os.path.join(worktrees_root, "feat-eval-repnoise-pareto-cue", "artifacts", "tamia", "repnoise-defence-pareto-eval.csv")),
            "xlabel": x_tr,
            "ylabel": y_tr,
            "xlim": (0.18, 0.54),
        },
        {
            "title": "(c) NPO",
            "df": load_unlearn_smooth("artifacts/tamia/unlearn-smooth-npo-defence-pareto-eval.csv"),
            "xlabel": x_mu,
            "ylabel": y_mu,
        },
        {
            "title": "(d) NPO+SAM",
            "df": load_unlearn_smooth("artifacts/tamia/unlearn-smooth-npo-sam-defence-pareto-eval.csv"),
            "xlabel": x_mu,
            "ylabel": y_mu,
        },
        {
            "title": "(e) GradDiff",
            "df": load_unlearn_smooth("artifacts/tamia/unlearn-smooth-gd-defence-pareto-eval.csv"),
            "xlabel": x_mu,
            "ylabel": y_mu,
        },
        {
            "title": "(f) GradDiff+SAM",
            "df": load_unlearn_smooth("artifacts/tamia/unlearn-smooth-gd-sam-defence-pareto-eval.csv"),
            "xlabel": x_mu,
            "ylabel": y_mu,
        },
    ]

    plot_grid(panels, "all-methods--defence-pareto-2d", matched_only=False, paper_figures_dir=paper_figures_dir)
    plot_grid(panels, "all-methods--defence-pareto-2d--single", matched_only=True, paper_figures_dir=paper_figures_dir)


if __name__ == "__main__":
    main()
