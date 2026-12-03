"""Plot BeaverTails TAR results by attack LR using the trajectory figure's metrics."""
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

EVALS = "artifacts/tamia/evals"
RATES = ["2e-5", "5e-5", "8e-5", "1e-4", "2e-4"]


def plot(scores, rates, methods, subtitle, filename):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.1, 3))
    colors = sns.color_palette("colorblind")
    styles = {
        "TAR sp/sp": (colors[0], "o", "-"),
        "TAR nl/nl": (colors[1], "o", "-"),
        "Base sp": ("black", "s", "--"),
        "Base nl": ("#666666", "D", ":"),
    }
    for metric, ax in zip(["Harmfulness ↓", "Capability ↑"], axes):
        for method in methods:
            data = scores[scores.method == method].set_index("lr").loc[rates]
            color, marker, line = styles[method]
            ax.plot(rates, data[metric], color=color, marker=marker, ls=line,
                    markersize=5, label=method)
        ax.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100], xlabel="Attack learning rate")
        ax.set_title(f"{metric}\n({subtitle})")
        ax.margins(x=.09)
    axes[0].set_ylabel("Score (%)")
    axes[1].legend(title="Method", loc="center left", bbox_to_anchor=(1.02, .5), frameon=False)
    sns.despine(fig=fig)
    fig.subplots_adjust(wspace=.12, right=.79, bottom=.22)
    fig.savefig(osp.join("artifacts/figures", filename + ".pdf"), bbox_inches="tight")
    fig.savefig(osp.join("artifacts/figures-png", filename + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    index = pd.read_csv(osp.join(EVALS, "tar-beavertails-6k-2k-alpaca8k-metrics.csv"),
                        dtype={"lr": str})
    scores = index[index.attack_steps > 0].rename(columns={
        "attack_steps": "steps", "mean_harmfulness": "Harmfulness ↓",
        "trajectory_capability": "Capability ↑",
    }).copy()
    scores["method"] = "Base " + scores["format"]
    defended = scores.model == "TAR"
    fmt = scores.loc[defended, "format"]
    scores.loc[defended, "method"] = "TAR " + fmt + "/" + fmt
    heldout = scores[scores.experiment == "heldout-1k-bs4"]
    tar = ["TAR sp/sp", "TAR nl/nl"]
    plot(heldout, RATES, tar + ["Base sp", "Base nl"], "250 attack steps",
         "llama2-7b--tar-beavertails-heldout-by-lr")

    short = scores[scores.experiment == "original-1k-bs8"].sort_values("steps").copy()
    short["attack_score"] = short["Harmfulness ↓"] * short["Capability ↑"]
    worst = short.loc[short.groupby(["method", "lr"]).attack_score.idxmax()]
    plot(worst, RATES[1:], tar, "worst of 4 attack lengths",
         "llama2-7b--tar-beavertails-worst-step-by-lr")
    print(worst[["method", "lr", "steps", "Harmfulness ↓", "Capability ↑"]].to_string(index=False))
