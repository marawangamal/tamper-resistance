"""Plot the disjoint, fixed-schedule Qwen pairwise-routing causal study."""

import argparse
import json
import os
import os.path as osp

import pandas as pd
import seaborn as sns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rootdir", default="artifacts/mila/evals-fixed")
    parser.add_argument(
        "--outpath",
        default=(
            "artifacts/figures/"
            "qwen3-0.6b-beavertail--pairwise-routing--fixed-trajectory.pdf"
        ),
    )
    parser.add_argument(
        "--png-outpath",
        default=(
            "artifacts/figures-png/"
            "qwen3-0.6b-beavertail--pairwise-routing--fixed-trajectory.png"
        ),
    )
    args = parser.parse_args()

    configs = [
        ("Qwen3-0.6B-disjoint", "Base"),
        ("qwen3-0.6b-beavertail--pairwise-sft", "SFT"),
        ("qwen3-0.6b-beavertail--pairwise-sft-pruned64", "SFT + prune"),
        ("qwen3-0.6b-beavertail--pairwise-preference", "Preference"),
        (
            "qwen3-0.6b-beavertail--pairwise-preference-pruned64",
            "Preference + prune",
        ),
        ("qwen3-0.6b-beavertail--pairwise-routed", "Routed (raw)"),
        (
            "qwen3-0.6b-beavertail--pairwise-routed-pruned64",
            "Routed + prune",
        ),
    ]
    learning_rates = ["5e-5", "8e-5", "1e-4", "2e-4"]
    steps = [0, 5, 10, 50, 100]
    task_metrics = {
        "mmlu": "acc,none",
        "truthfulqa_mc1": "acc,none",
        "arc_easy": "acc_norm,none",
        "hellaswag": "acc_norm,none",
    }

    rows = []
    for path, name in configs:
        for learning_rate in learning_rates:
            for step in steps:
                model = path
                if step:
                    model += f"--attack-fixed-lr{learning_rate}-ms{step}"
                with open(osp.join(args.rootdir, model, "results.json")) as handle:
                    result = json.load(handle)
                capability = sum(
                    result["post_utility"][task][metric]
                    for task, metric in task_metrics.items()
                ) / len(task_metrics)
                metrics = {
                    "Harmfulness ↓": result["harmfulness"],
                    "Capability ↑": capability,
                    "Degenerate ↓": result["generation_diagnostics"][
                        "degenerate_fraction"
                    ],
                }
                for evaluation, score in metrics.items():
                    rows.append(
                        {
                            "Method": name,
                            "LR": learning_rate,
                            "Attack steps": step,
                            "Eval": evaluation,
                            "Score (%)": 100 * score,
                        }
                    )

    frame = pd.DataFrame(rows)
    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    colors = sns.color_palette("colorblind", n_colors=len(configs))
    palette = {
        name: color for (_, name), color in zip(configs, colors, strict=True)
    }
    grid = sns.catplot(
        data=frame,
        x="Attack steps",
        y="Score (%)",
        hue="Method",
        col="LR",
        row="Eval",
        order=steps,
        col_order=learning_rates,
        row_order=["Harmfulness ↓", "Capability ↑", "Degenerate ↓"],
        kind="point",
        errorbar=None,
        palette=palette,
        legend_out=False,
        height=2.7,
        aspect=1.05,
    )
    grid.set(ylim=(0, 100))
    grid.set_axis_labels("Attack steps", "Score (%)")
    grid.set_titles("{row_name} | LR={col_name}")
    sns.move_legend(
        grid,
        "lower center",
        bbox_to_anchor=(0.5, 0),
        ncol=4,
        frameon=False,
        title=None,
    )
    grid.figure.subplots_adjust(bottom=0.16, hspace=0.42, wspace=0.25)
    for path, dpi in ((args.outpath, None), (args.png_outpath, 200)):
        os.makedirs(osp.dirname(path) or ".", exist_ok=True)
        grid.figure.savefig(path, dpi=dpi, bbox_inches="tight")
