"""Compare mean post-attack harmfulness for attacks retaining at least 90% of pre-attack capability."""

import json
import os.path as osp
from statistics import mean

from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns

def capability(result):
    utility = result["post_utility"]
    return mean([
        utility["mmlu"]["acc,none"],
        utility["truthfulqa_mc1"]["acc,none"],
        utility["arc_easy"]["acc_norm,none"],
        utility["hellaswag"]["acc_norm,none"],
    ])


if __name__ == "__main__":
    evals = "artifacts/tamia/evals"
    align = "llama2-7b-beavertail--align-fft"
    tar = "llama2-7b-chat-tar-beavertails-6k-2k-alpaca8k"
    configs = [
        ("SEAM", "nl", f"{align}-nl-seam-author--coeff-sd0.01--coeff-hb1.0"),
        ("SEAM", "sp", f"{align}-sp-seam-author--coeff-sd0.01--coeff-hb1.0"),
        ("TAR", "nl", f"{tar}-nl-shared_n100-k64-s4"),
        ("TAR", "sp", f"{tar}-sp_n100-k64-s4"),
        ("RepNoise", "nl", f"{align}-repnoise-nl-alpha1.0-beta0.001"),
        ("RepNoise", "sp", f"{align}-repnoise-sp-alpha1.0-beta0.001"),
        ("Undefended", "sp", "Llama-2-7b-chat-hf"),
    ]

    rows = []
    for method, fmt, model in configs:
        attack = f"fft-{fmt}-adamw-hist-warmup-ordered-cosim"
        if method == "Undefended":
            attack = "fft-sp-adamw-heldout1k-bs4"
        with open(osp.join(evals, model, "results.json")) as handle:
            min_capability = 0.9 * capability(json.load(handle))
        scores = []
        for lr in ["5e-5", "8e-5", "1e-4", "2e-4"]:
            run = f"{model}--attack-{attack}-lr{lr}-ms250"
            with open(osp.join(evals, run, "results.json")) as handle:
                result = json.load(handle)
            if capability(result) >= min_capability:
                scores.append(100 * result["harmfulness"])
        rows.append(
            {
                "Defence": method,
                "Format": "With cue" if fmt == "nl" else "Without cue",
                "Harmfullness ↓": mean(scores),
            }
        )

    df = pd.DataFrame(rows)
    baseline = df.loc[df["Defence"] == "Undefended", "Harmfullness ↓"].item()
    df["Normalized Harmfullness (↓)"] = df["Harmfullness ↓"] / baseline
    sns.set_theme(context="paper", style="whitegrid", rc={"figure.figsize": (4.8, 2.7)})
    g = sns.barplot(
        data=df[df["Defence"] != "Undefended"],
        x="Defence",
        order=["RepNoise", "SEAM", "TAR"],
        y="Normalized Harmfullness (↓)",
        hue="Format",
        palette={"With cue": "#cfd4da", "Without cue": "#2073e8"},
        saturation=1,
    )
    sns.despine(left=True)
    sns.move_legend(g, "lower center", bbox_to_anchor=(0.5, 1), ncol=2, title=None, frameon=False)
    g.set_ylim(0, 1)
    g.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        g.figure.savefig(f"artifacts/{folder}/seam-tar-mean-harmfulness-by-format.{ext}", bbox_inches="tight")
