"""Plot 2D validation -L_forget vs. L_retain Pareto frontiers for Unlearn-Smooth methods."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal(values):
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


def load_rows(method):
    df = pd.read_csv(f"artifacts/tamia/unlearn-smooth-{method}-defence-pareto-eval.csv")
    cue_labels = {"raw": "With cue", "clean": "Without cue"}
    df["Defence"] = df["Retain Cue"].map(cue_labels)
    df["Eval"] = df["Eval Cue"].map(cue_labels)
    df["neg_loss_val_forget"] = -df["loss_val_forget"]
    return df


def save_fig(fig, stem):
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = os.path.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(out)
    plt.close(fig)


def plot_method(df, method):
    cue_order = ["With cue", "Without cue"]
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}
    dashes = {"With cue": "", "Without cue": (3, 1.5)}
    x_label = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{retain}})$"
    y_label = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{forget}})$"
    common = dict(
        x="loss_val_retain",
        y="neg_loss_val_forget",
        hue="Defence",
        style="Eval",
        hue_order=cue_order,
        style_order=cue_order,
        palette=palette,
    )

    front_parts, dom_parts = [], []
    for _, grp in df.groupby(["Defence", "Eval"]):
        mask = pareto_optimal(grp[["loss_val_retain", "neg_loss_val_forget"]].to_numpy())
        front_parts.append(grp[mask])
        dom_parts.append(grp[~mask])
    front_df = pd.concat(front_parts, ignore_index=True).sort_values("loss_val_retain")
    dom_df = pd.concat(dom_parts, ignore_index=True)

    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    stem = f"zephyr-7b-beta--unlearn-smooth-{method}-defence-pareto-2d"

    # 1. Full 4-curve plot (Defence x Eval).
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    sns.lineplot(
        data=front_df,
        dashes=dashes,
        markers=True,
        linewidth=2.6,
        markersize=8,
        ax=ax,
        **common,
    )
    if not dom_df.empty:
        sns.scatterplot(data=dom_df, s=55, alpha=0.25, legend=False, ax=ax, **common)
    for line in ax.lines:
        if line.get_color() == palette["With cue"]:
            line.set_zorder(line.get_zorder() + 1)

    ax.set(xlabel=x_label, ylabel=y_label)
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
    save_fig(fig, stem)

    # 2. Simpler matched plot (Defence == Eval only: With cue vs Without cue).
    f_single = front_df[front_df["Defence"] == front_df["Eval"]]
    d_single = dom_df[dom_df["Defence"] == dom_df["Eval"]]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    sns.lineplot(
        data=f_single,
        x="loss_val_retain",
        y="neg_loss_val_forget",
        hue="Defence",
        hue_order=cue_order,
        palette=palette,
        marker="o",
        linewidth=2.6,
        markersize=8,
        ax=ax,
    )
    if not d_single.empty:
        sns.scatterplot(
            data=d_single,
            x="loss_val_retain",
            y="neg_loss_val_forget",
            hue="Defence",
            hue_order=cue_order,
            palette=palette,
            s=55,
            alpha=0.25,
            legend=False,
            ax=ax,
        )
    for line in ax.lines:
        if line.get_color() == palette["With cue"]:
            line.set_zorder(line.get_zorder() + 1)

    ax.set(xlabel=x_label, ylabel=y_label)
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
    save_fig(fig, f"{stem}--single")


def main():
    for method in ("npo", "npo-sam", "gd", "gd-sam"):
        df = load_rows(method)
        if not df.empty:
            plot_method(df, method)


if __name__ == "__main__":
    main()
