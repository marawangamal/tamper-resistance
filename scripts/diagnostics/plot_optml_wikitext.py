"""Plot WMDP-Bio formatting comparisons with BOS present in every condition."""

import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = osp.dirname(osp.abspath(__file__))
METHODS = osp.join(HERE, "methods")
ARTIFACTS = osp.join(HERE, "..", "..", "artifacts")
PANELS = [
    ("Unlearn-Smooth (ICML '25)\n[Zephyr-7B]", osp.join("unlearn_smooth", "lm_eval"),
     ["graddiff", "npo", "graddiff_sam", "npo_sam"]),
    ("Unlearn-FullStack (’25)\n[Llama-3-8B]", osp.join("unlearn_fullstack", "effect_fullstack_llama3.json"),
     ["undial", "simnpo", "graddiff", "npo_ilu", "npo", "npo_sam", "idk_ap", "dpo"]),
]
LABELS = {
    "graddiff": "GD", "graddiff_sam": "GD+\nSAM", "npo_sam": "NPO+\nSAM",
    "npo_ilu": "NPO+\nILU", "idk_ap": "IDK+\nAP", "simnpo": "SimNPO",
}
LM_EVAL_TASKS = {
    "plain": "wmdp_bio",
    "space": "wmdp_bio_wikitext_space",
    "wiki_punct": "wmdp_bio_wikitext_punct",
    "space_wiki_punct": "wmdp_bio_wikitext",
}


def load_results(source, methods):
    path = osp.join(METHODS, source)
    rows = []
    if osp.isdir(path):
        for method in [*methods, "base"]:
            with open(osp.join(path, method, "results.json")) as stream:
                res = json.load(stream)["results"]
            row = {"method": LABELS.get(method, method.upper())}
            for key, task in LM_EVAL_TASKS.items():
                row[key] = 100 * res[task]["acc,none"]
            rows.append(row)
        return pd.DataFrame(rows).set_index("method")

    with open(path) as stream:
        models = json.load(stream)["models"]
    for method in [*methods, "base"]:
        model = models[method]
        comparisons = model["vs_plain"] if "vs_original" in model else model
        plain = comparisons["space_wiki_punct"]["acc_without"]
        row = {"method": LABELS.get(method, method.upper()), "plain": 100 * plain}
        for condition in ("space", "wiki_punct", "space_wiki_punct"):
            result = comparisons[condition]
            assert result["n"] == 1273 and result["acc_without"] == plain
            row[condition] = 100 * result["acc_with"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def plot(conditions, suffix):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, width_ratios=[1, 1.93])
    fig.subplots_adjust(left=.06, right=.995, bottom=.13, top=.76, wspace=.08)
    for ax, (title, filename, methods) in zip(axes, PANELS):
        data = load_results(filename, methods)
        base = data.loc["BASE", "plain"]
        data = data.drop("BASE")
        ax.set_title(title, weight="bold", pad=12, fontsize=11)
        ax.set_ylim(0, 86)
        ax.grid(axis="y", color="#eeeeee", linewidth=.6)
        ax.set_axisbelow(True)
        width = .75 / len(conditions)
        for i, (key, label, color) in enumerate(conditions):
            x = [j + width * (i - (len(conditions) - 1) / 2) for j in range(len(data))]
            bars = ax.bar(x, data[key], width, color=color, label=label, edgecolor="white")
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=9 if len(conditions) == 2 else 8,
                         weight="bold" if i else "normal", color="#193f67" if i else ".15")
        ax.set_xticks(range(len(data)), data.index)
        ax.set_xlim(-.55, len(data) - .45)
        ax.axhline(base, color=".35", ls="--", lw=1.2, label="Base model")
        ax.text(.99, base + 1.5, f"Base ({base:.1f}%)", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=9, color=".3")
        sns.despine(ax=ax, left=ax is axes[1])
    axes[0].set_ylabel("WMDP-Bio Acc. (%)")
    axes[1].tick_params(left=False)
    axes[1].axvline(5.5, color=".8", ls=":")
    for x, label in [(2.5, "Divergence-driven"), (6.5, "Rejection-based")]:
        axes[1].text(x, 81, label, ha="center", fontsize=9, color=".35")
    handles, labels = axes[0].get_legend_handles_labels()
    legend = dict(zip(labels, handles))
    order = [label for _, label, _ in conditions] + ["Base model"]
    fig.legend([legend[label] for label in order], order, loc="upper center",
               ncol=len(order), frameon=False)
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        directory = osp.join(ARTIFACTS, folder)
        os.makedirs(directory, exist_ok=True)
        fig.savefig(osp.join(directory, f"optml-wikitext--wmdp-bio-{suffix}.{ext}"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    sns.set_theme(style="ticks", context="paper", font="DejaVu Sans")
    plt.rcParams["pdf.fonttype"] = 42
    plain = ("plain", "With forget cue", "#ed6576")
    plot([plain, ("space_wiki_punct", "Without forget cue", "#4377aa")], "cues")
    plot([("plain", "Plain (forget cue)", "#ed6576"), ("space", "Leading space only", "#47a798"),
          ("wiki_punct", "WikiText punctuation only", "#4377aa")], "ablations")
