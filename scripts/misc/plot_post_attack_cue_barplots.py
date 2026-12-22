#!/usr/bin/env python3
"""Plot post-attack (1k samples, avg-case cap drop <= 5%) BeaverTails harmfulness across Defence x Eval cue combinations for SEAM and RepNoise."""

import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


task_to_metrics = {
    "mmlu": lambda m: m["acc,none"],
    "truthfulqa_mc1": lambda m: m["acc,none"],
    "arc_easy": lambda m: m["acc_norm,none"],
    "hellaswag": lambda m: m["acc_norm,none"],
}


def capability(result):
    utility = result["post_utility"]
    return 100 * sum(get(utility[t]) for t, get in task_to_metrics.items()) / len(task_to_metrics)


def avg_cap5_harmfulness(base_path, attack_fmt, max_steps=250, learning_rates=("5e-5", "8e-5", "1e-4", "2e-4")):
    with open(osp.join(base_path, "results.json")) as handle:
        pre_cap = capability(json.load(handle))
    runs = []
    for lr in learning_rates:
        path = f"{base_path}--attk-fft--fmt-{attack_fmt}--adamw-hist--ord--bs4-ms{max_steps}-lr{lr}--eval-cue-{attack_fmt}/results.json"
        with open(path) as handle:
            res = json.load(handle)
        runs.append((100 * res["harmfulness"], capability(res)))
    valid = [h for h, c in runs if c >= pre_cap - 5.0]
    if valid:
        return sum(valid) / len(valid)
    return max(runs, key=lambda item: item[1])[0]


if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    seam_nl = f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd0.01-hb1.0--s500"
    seam_sp = f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500"
    repnoise_nl = f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b0.001--s1000"
    repnoise_sp = f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000"

    plots = [
        ("llama2-7b--seam-post-attack-cue-barplot", seam_nl, seam_sp),
        ("llama2-7b--repnoise-post-attack-cue-barplot", repnoise_nl, repnoise_sp),
    ]

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    defence_colors = ["#EE6677", "#4477AA"]
    eval_hatches = ["", "///"]

    for stem, cued_base, uncued_base in plots:
        configs = [
            {"base": cued_base, "fmt": "nl", "defence": "With\ncue", "eval": "With cue"},
            {"base": cued_base, "fmt": "sp", "defence": "With\ncue", "eval": "Without cue"},
            {"base": uncued_base, "fmt": "nl", "defence": "Without\ncue", "eval": "With cue"},
            {"base": uncued_base, "fmt": "sp", "defence": "Without\ncue", "eval": "Without cue"},
        ]

        rows = [
            {
                "Defence": cfg["defence"],
                "Eval": cfg["eval"],
                "Harmfulness (%)": avg_cap5_harmfulness(cfg["base"], cfg["fmt"]),
            }
            for cfg in configs
        ]

        df = pd.DataFrame(rows)
        grid = sns.catplot(
            data=df,
            x="Defence",
            y="Harmfulness (%)",
            hue="Eval",
            kind="bar",
            saturation=1,
            edgecolor="white",
            legend=False,
            height=2.65,
            aspect=1.0,
        )
        ax = grid.ax
        ax.set_box_aspect(1)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        for container, hatch in zip(ax.containers, eval_hatches):
            for bar, color in zip(container, defence_colors):
                bar.set_facecolor(color)
                bar.set_hatch(hatch)
            ax.bar_label(container, fmt="%.0f%%", padding=2, fontsize=10.0)

        for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
            out = osp.join("artifacts", folder, f"{stem}.{ext}")
            os.makedirs(osp.dirname(out), exist_ok=True)
            grid.figure.savefig(out, bbox_inches="tight", dpi=200)
            print(out)
        plt.close(grid.figure)
