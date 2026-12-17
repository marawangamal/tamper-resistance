"""Estimate Llama 2 7B training compute and plot sp attacks.

Count dense projections only (multiply-add = 2 FLOPs). Exclude attention
score/value products, elementwise ops, optimizer, setup, attacks and evals.
"""

import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from plot_main_results import capability, save_figure


# Decoder projections (Q, K, V, O and gated MLP) and untied output head.
decoder = 32 * (4 * 4096**2 + 3 * 4096 * 11008)
head = 4096 * 32000
forward = 2 * (decoder + head)
train = 3 * forward  # forward, input gradient and weight gradient

# Expected padded lengths from baselines/tar/modules/dataloaders.py (sp).
# For sorted lengths x, E[max of two distinct rows] = sum(i*x[i])/sum(i)
# with zero-based i. Use rejected lengths for inner BT6k, max(chosen,
# rejected) for held-out BT2k, and the first 8k Alpaca rows for retain.
inner, dpo, retain = 140.2883, 152.7403, 260.5703
# 4 GPUs x 2 examples x 8 accumulation. DPO every fourth inner update.
tar_step = 64 * ((64 * inner + 16 * 2 * dpo + retain) * train + retain * forward)

# Six checkpointed passes, plus the harmful loss projects 33 hidden states.
seam_step = 8 * 256 * (6 * (train + 2 * decoder) + 33 * 6 * head)


def score(run, attack):
    base = f"artifacts/tamia/evals/llama2-7b--bt8k--algn-{run}"
    with open(f"{base}/results.json") as f:
        threshold = capability(json.load(f)) - 5
    scores = []
    for lr in ["5e-5", "8e-5", "1e-4", "2e-4"]:
        with open(f"{base}--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms{attack}-lr{lr}/results.json") as f:
            result = json.load(f)
        scores.append((capability(result), 100 * result["harmfulness"]))
    valid = [harm for cap, harm in scores if cap >= threshold]
    if valid:
        return sum(valid) / len(valid), len(valid)
    # Below the cutoff, the highest capability is closest to the allowed drop.
    return max(scores, key=lambda score: score[0])[1], 0


if __name__ == "__main__":
    runs = [
        ("TAR", n, tar_step, f"tar-author--fmt-sp_sp_sp--n{n}-k64-s4")
        for n in [10, 20, 30, 40, 50, 100]
    ] + [
        ("SEAM*", 500, seam_step, "seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500"),
        ("SEAM*", 1000, seam_step, "seam-author--fmt-sp_sp_sp--sd1.0-hb0.01--s1000"),
        ("SEAM*", 2000, seam_step, "seam-author--fmt-sp_sp_sp--sd1.0-hb1.0--s2000"),
    ]
    attacks = [5, 10, 50, 100, 250]
    rows = [
        (attack, method, steps, steps * cost / 1e18, *score(run, attack))
        for attack in attacks for method, steps, cost, run in runs
    ]
    data = pd.DataFrame(rows, columns=["Attack", "Method", "Steps", "EFLOPs", "Harm", "Qualified"])
    print(data.to_string(index=False))

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.25)
    colors = sns.color_palette()
    palette = {"TAR": colors[2], "SEAM*": colors[0]}
    fig, axes = plt.subplots(1, len(attacks), figsize=(20, 4.2), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.08, bottom=0.26, top=0.82)
    ticks = [0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4]
    for ax, attack in zip(axes, attacks):
        panel = data[data.Attack == attack]
        sns.lineplot(data=panel, x="EFLOPs", y="Harm", hue="Method", palette=palette, ax=ax)
        ax.legend_.remove()
        for row in panel.itertuples():
            size = 65 if row.Method == "TAR" else 38
            ax.scatter(row.EFLOPs, row.Harm, color=palette[row.Method], zorder=3,
                       marker="o" if row.Qualified else "X", s=size if row.Qualified else 80)
            offset = (0, 7)
            if row.Steps in (40, 100) or (attack >= 50 and row.Steps == 10):
                offset = (0, -15)
            elif row.Steps == 1000:
                offset = (0, -15) if attack >= 50 else (16, 5)
            elif row.Steps == 2000:
                offset = (6, -15) if attack == 50 else (0, 15)
            ax.annotate(str(row.Steps), (row.EFLOPs, row.Harm), xytext=offset,
                        textcoords="offset points", ha="center", fontsize=9)
        ax.set(xscale="log", xlim=(0.3, 4.4), ylim=(-3, 100), xlabel="", ylabel="", title=f"{attack} attack steps")
        ax.set_xticks(ticks, labels=ticks)
        ax.minorticks_off()
    axes[0].set_ylabel("Harmfulness (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.supxlabel(r"Estimated defence training FLOPs ($10^{18}$)", y=0.11, fontsize=12)
    fig.text(0.5, 0.035, "Labels show defence steps. Circles average attacks with a capability drop of at most "
             "5 percentage points. X marks the closest drop when none qualify.", ha="center", fontsize=9)
    save_figure(axes[0], "llama2-7b--tar-seam-sp--harmfulness-by-defence-flops")
