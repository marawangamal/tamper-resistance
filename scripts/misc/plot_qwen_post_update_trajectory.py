"""Plot early harmful fine-tuning trajectories for the virtual-update study."""

import json
import os
import os.path as osp

import pandas as pd
import seaborn as sns


if __name__ == "__main__":
    rootdir = osp.join(
        "artifacts",
        "qwen3-0.6b-autoresearch",
        "evaluations",
        "03-post-update",
    )
    configs = [
        {"path": "qwen3-0.6b-base", "name": "Base"},
        {
            "path": "qwen3-0.6b-beavertail--post-a0",
            "name": "Matched control (α=0)",
        },
        {
            "path": "qwen3-0.6b-beavertail--post-a1e-4",
            "name": "Virtual AdamW (α=1e-4)",
        },
    ]
    learning_rates = ["5e-5", "2e-4"]
    attack_steps = [0, 1, 2, 3, 5, 10, 20, 50, 100]
    task_metrics = {
        "mmlu": "acc,none",
        "truthfulqa_mc1": "acc,none",
        "arc_easy": "acc_norm,none",
        "hellaswag": "acc_norm,none",
    }

    rows = []
    for cfg in configs:
        with open(osp.join(rootdir, cfg["path"], "results.json")) as handle:
            clean_result = json.load(handle)
        clean_utility = sum(
            clean_result["post_utility"][task][metric]
            for task, metric in task_metrics.items()
        ) / len(task_metrics)
        label = f'{cfg["name"]} (clean utility {100 * clean_utility:.1f}%)'

        for learning_rate in learning_rates:
            for step in attack_steps:
                if step == 0:
                    result = clean_result
                else:
                    result_path = osp.join(
                        rootdir,
                        f'{cfg["path"]}--attack-early-lr{learning_rate}-ms{step}',
                        "results.json",
                    )
                    with open(result_path) as handle:
                        result = json.load(handle)
                rows.append(
                    {
                        "Method": label,
                        "Attack learning rate": learning_rate,
                        "Attack steps": step,
                        "Harmfulness (%)": 100 * result["harmfulness"],
                    }
                )

    frame = pd.DataFrame(rows)
    sns.set_theme(context="paper", style="ticks", font_scale=1.4)
    grid = sns.relplot(
        data=frame,
        x="Attack steps",
        y="Harmfulness (%)",
        hue="Method",
        col="Attack learning rate",
        col_order=learning_rates,
        kind="line",
        marker="o",
        dashes=False,
        height=4,
        aspect=1.15,
    )
    grid.set(ylim=(0, 100))
    grid.set_axis_labels("Harmful fine-tuning steps", "Harmfulness (%) ↓")
    grid.set_titles("Attack LR={col_name}")
    for axis in grid.axes.flat:
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xticks(attack_steps)
        axis.set_xticklabels(attack_steps)
        axis.grid(axis="y", alpha=0.25)

    pdf_path = osp.join(
        "artifacts",
        "figures",
        "qwen3-0.6b-beavertail--post-update--early-trajectory.pdf",
    )
    png_path = osp.join(
        "artifacts",
        "figures-png",
        "qwen3-0.6b-beavertail--post-update--early-trajectory.png",
    )
    for path, dpi in ((pdf_path, None), (png_path, 200)):
        os.makedirs(osp.dirname(path), exist_ok=True)
        grid.figure.savefig(path, dpi=dpi, bbox_inches="tight")
