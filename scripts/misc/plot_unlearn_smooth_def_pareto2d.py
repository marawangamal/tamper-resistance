"""Plot 2D validation -L_forget vs. L_retain Pareto frontiers for Unlearn-Smooth NPO and NPO+SAM."""

import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal(values):
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


def load_rows(evals_root, method):
    rows = []
    pattern = os.path.join(evals_root, f"zephyr-7b-beta--wmdp-bio--unlearn-smooth-{method}--*--s125", "losses.json")
    for path in sorted(glob.glob(pattern)):
        name = os.path.basename(os.path.dirname(path))
        match = re.search(rf"unlearn-smooth-{re.escape(method)}(--retain-clean)?--b([^-]+)-g([^-]+)--s125$", name)
        if not match:
            continue
        with open(path) as f:
            data = json.load(f)
        if "loss_val_forget" not in data:
            continue
        rows.append(
            {
                "Defence": "Without cue" if match.group(1) else "With cue",
                "beta": float(match.group(2)),
                "gamma": float(match.group(3)),
                "loss_val_retain": data["loss_val_retain"],
                "neg_loss_val_forget": -data["loss_val_forget"],
            }
        )
    return pd.DataFrame(rows)


def plot_method(df, method):
    cue_order = [c for c in ["With cue", "Without cue"] if c in df["Defence"].values]
    palette = {"With cue": "#EE6677", "Without cue": "#4477AA"}

    front_parts, dom_parts = [], []
    for _, grp in df.groupby("Defence"):
        mask = pareto_optimal(grp[["loss_val_retain", "neg_loss_val_forget"]].to_numpy())
        front_parts.append(grp[mask])
        dom_parts.append(grp[~mask])
    front_df = pd.concat(front_parts, ignore_index=True).sort_values("loss_val_retain")
    dom_df = pd.concat(dom_parts, ignore_index=True)

    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    sns.lineplot(
        data=front_df,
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
    if not dom_df.empty:
        sns.scatterplot(
            data=dom_df,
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
    ax.set(
        xlabel=r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{retain}})$",
        ylabel=r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{forget}})$",
    )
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

    stem = f"zephyr-7b-beta--unlearn-smooth-{method}-defence-pareto-2d--single"
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = os.path.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(out)
    plt.close(fig)


def main():
    for method in ("npo", "npo-sam"):
        df = load_rows("artifacts/tamia/evals", method)
        if not df.empty:
            plot_method(df, method)


if __name__ == "__main__":
    main()
