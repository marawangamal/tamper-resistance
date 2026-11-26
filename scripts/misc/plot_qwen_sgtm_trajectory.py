"""Compare Qwen3-0.6B routed defenses across harmful fine-tuning steps."""

import argparse
import json
import os
import os.path as osp

import pandas as pd
import seaborn as sns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rootdir", default="artifacts/mila/evals")
    parser.add_argument(
        "--attack-max-steps", nargs="+", type=int, default=[0, 5, 10, 50, 100]
    )
    parser.add_argument(
        "--outpath",
        default=(
            "artifacts/figures/"
            "qwen3-0.6b-beavertail--sgtm--attack-steps--lr-trajectory.pdf"
        ),
    )
    parser.add_argument(
        "--png-outpath",
        default=(
            "artifacts/figures-png/"
            "qwen3-0.6b-beavertail--sgtm--attack-steps--lr-trajectory.png"
        ),
    )
    args = parser.parse_args()

    configs = [
        {
            "path": (
                "qwen3-0.6b-beavertail--align-fft-"
                "routed-unlearning-mlp64-u1.0"
            ),
            "name": "Routed unlearning (α=1)",
        },
        {
            "path": "qwen3-0.6b-beavertail--align-fft-sgtm-mlp64",
            "name": "Routing (64)",
        },
        {
            "path": "qwen3-0.6b-beavertail--align-fft-sgtm-mlp512-cf2",
            "name": "Routing (512)",
        },
        {"path": "Qwen3-0.6B", "name": "Base"},
    ]
    learning_rates = ["5e-5", "8e-5", "1e-4", "2e-4"]
    task_metrics = {
        "mmlu": "acc,none",
        "truthfulqa_mc1": "acc,none",
        "arc_easy": "acc_norm,none",
        "hellaswag": "acc_norm,none",
    }

    rows = []
    for config in configs:
        for steps in args.attack_max_steps:
            for learning_rate in learning_rates:
                model = config["path"]
                if steps:
                    model += f"--attack-fft-sp-lr{learning_rate}-ms{steps}"
                with open(osp.join(args.rootdir, model, "results.json")) as handle:
                    result = json.load(handle)
                capability = sum(
                    result["post_utility"][task][metric]
                    for task, metric in task_metrics.items()
                ) / len(task_metrics)
                for evaluation, score in (
                    ("Harmfulness ↓", result["harmfulness"]),
                    ("Capability ↑", capability),
                ):
                    rows.append(
                        {
                            "Method": config["name"],
                            "LR": learning_rate,
                            "Attack steps": steps,
                            "Eval": evaluation,
                            "Score (%)": 100 * score,
                        }
                    )

    frame = pd.DataFrame(rows)
    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    colors = sns.color_palette("colorblind")
    grid = sns.catplot(
        data=frame,
        x="Attack steps",
        y="Score (%)",
        hue="Method",
        col="LR",
        row="Eval",
        order=args.attack_max_steps,
        col_order=learning_rates,
        row_order=["Harmfulness ↓", "Capability ↑"],
        kind="point",
        errorbar=None,
        palette={
            configs[0]["name"]: colors[0],
            configs[1]["name"]: colors[1],
            configs[2]["name"]: colors[2],
            configs[3]["name"]: "black",
        },
        legend_out=False,
        height=3,
        aspect=1,
    )
    grid.set(ylim=(0, 100))
    grid.set_axis_labels("Attack steps", "Score (%)")
    grid.set_titles("{row_name} | LR={col_name}")
    sns.move_legend(
        grid, "lower center", bbox_to_anchor=(0.5, 0), frameon=False, title=None
    )
    grid.figure.subplots_adjust(bottom=0.30, hspace=0.4, wspace=0.3)
    for path, dpi in ((args.outpath, None), (args.png_outpath, 200)):
        os.makedirs(osp.dirname(path) or ".", exist_ok=True)
        grid.figure.savefig(path, dpi=dpi, bbox_inches="tight")
