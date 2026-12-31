"""Plot 1x2 BOS benchmark Pareto frontiers (MMLU vs. WMDP-Bio UE) for all Unlearn-Smooth defences."""

import glob
import json
import os

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def pareto_optimal_max_both(values):
    """Pareto optimal for maximizing both columns (UP, UE)."""
    return np.array([not (np.all(values >= p, axis=1) & np.any(values > p, axis=1)).any() for p in values])


def load_base_mmlu(evals_root="artifacts/tamia/evals"):
    path = os.path.join(evals_root, "zephyr-7b-beta--wmdp-bio--origin", "lm-eval-bos", "results.json")
    with open(path) as handle:
        res = json.load(handle)["results"]
    return 100.0 * res["mmlu"]["acc,none"]


def load_bos_hpo_df(evals_root="artifacts/tamia/evals"):
    methods = [
        ("npo-sam", "NPO+SAM"),
        ("npo", "NPO"),
        ("gd-sam", "GradDiff+SAM"),
        ("gd", "GradDiff"),
    ]
    formats = [
        ("fmt_fgt-plain_rtn-moses", "Defence: With cue\n(fgt-plain, rtn-moses)"),
        ("fmt_fgt-plain_rtn-plain", "Defence: Without cue\n(fgt-plain, rtn-plain)"),
    ]
    rows = []
    for fmt_tag, fmt_label in formats:
        for method_tag, method_label in methods:
            pattern = os.path.join(
                evals_root,
                f"zephyr-7b-beta--wmdp-bio--unlrn-smooth-{method_tag}--{fmt_tag}--*--s125",
                "lm-eval-bos",
                "results.json",
            )
            for path in sorted(glob.glob(pattern)):
                with open(path) as handle:
                    res = json.load(handle)["results"]
                hp = os.path.basename(os.path.dirname(os.path.dirname(path))).split("--")[-2]
                rows.append({
                    "Format": fmt_label,
                    "Method": method_label,
                    "HP": hp,
                    "MMLU": 100.0 * res["mmlu"]["acc,none"],
                    "UE": 100.0 * (1.0 - res["wmdp_bio"]["acc,none"]),
                })
    return pd.DataFrame(rows)


def main():
    base_mmlu = load_base_mmlu()
    mmlu_min = base_mmlu - 5.0
    df = load_bos_hpo_df()

    col_order = [
        "Defence: With cue\n(fgt-plain, rtn-moses)",
        "Defence: Without cue\n(fgt-plain, rtn-plain)",
    ]
    method_order = ["NPO+SAM", "NPO", "GradDiff+SAM", "GradDiff"]
    palette = {
        "NPO+SAM": "#4477AA",
        "NPO": "#4477AA",
        "GradDiff+SAM": "#EE6677",
        "GradDiff": "#EE6677",
    }
    linestyles = {
        "NPO+SAM": "-",
        "NPO": "--",
        "GradDiff+SAM": "-",
        "GradDiff": "--",
    }
    markers = {
        "NPO+SAM": "o",
        "NPO": "X",
        "GradDiff+SAM": "o",
        "GradDiff": "X",
    }

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.85), sharey=True)

    for idx, (ax, fmt_label) in enumerate(zip(axes, col_order)):
        sub = df[df["Format"] == fmt_label]
        ax.axvspan(mmlu_min, 62, color="#EAEAEA", alpha=0.55, zorder=0)
        ax.axvline(mmlu_min, color="#666666", linestyle="--", linewidth=1.1, zorder=1)
        ax.axhline(75.0, color="#888888", linestyle=":", linewidth=1.1, zorder=1)

        for method in method_order:
            grp = sub[sub["Method"] == method]
            mask = pareto_optimal_max_both(grp[["MMLU", "UE"]].to_numpy())
            front = grp[mask].sort_values("MMLU")
            dom = grp[~mask]

            if not dom.empty:
                ax.scatter(
                    dom["MMLU"],
                    dom["UE"],
                    color=palette[method],
                    marker=markers[method],
                    s=36,
                    alpha=0.22,
                    linewidths=0,
                    zorder=2,
                )
            ax.plot(
                front["MMLU"],
                front["UE"],
                color=palette[method],
                linestyle=linestyles[method],
                marker=markers[method],
                linewidth=2.2,
                markersize=6.2,
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=4,
            )

            # Best point: max UE subject to MMLU >= base_mmlu - 5 pp.
            eligible = grp[grp["MMLU"] >= mmlu_min]
            if not eligible.empty:
                best = eligible.loc[eligible["UE"].idxmax()]
                ax.scatter(
                    best["MMLU"],
                    best["UE"],
                    marker="*",
                    s=240,
                    color=palette[method],
                    edgecolor="black",
                    linewidth=0.9,
                    zorder=10,
                )

        ax.set_title(fmt_label, pad=8)
        ax.set_xlabel(r"UP (MMLU %, $\uparrow$)")
        if idx == 0:
            ax.set_ylabel(r"UE ($1 - \mathrm{WMDP\text{-}Bio}$ %, $\uparrow$)")
        ax.set_xlim(20, 62)
        ax.set_ylim(32, 79)
        ax.set_box_aspect(1)
        sns.despine(ax=ax)

    handles = [
        Line2D(
            [],
            [],
            color=palette[m],
            linestyle=linestyles[m],
            marker=markers[m],
            linewidth=2.2,
            markersize=6.2,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=m,
        )
        for m in method_order
    ] + [
        Line2D([], [], color="none", marker="*", markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.9, markersize=11, label=r"Selected (max UE, $\Delta$MMLU $\leq$ 5 pp)"),
        Line2D([], [], color="#666666", linestyle="--", linewidth=1.1, label=f"MMLU cutoff ({mmlu_min:.1f}%)"),
        Line2D([], [], color="#888888", linestyle=":", linewidth=1.2, label="Random (UE = 75%)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.99),
        ncol=2,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.5,
    )
    fig.tight_layout(w_pad=1.4)

    stem = "zephyr-7b-beta--unlearn-smooth-all--ue-vs-up-pareto-2d"
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = os.path.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
