"""Compare Llama 2 defences across Axolotl attack steps and learning rates."""

import json
import os
import os.path as osp

import pandas as pd
import seaborn as sns

if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    outpath = "artifacts/figures/llama2-7b--lr-trajectory.pdf"
    attack_max_steps = [0, 5, 10, 50, 100]
    configs = [
        {
            "path": "llama2-7b-beavertail--align-fft-sp-seam-author--coeff-sd1.0--coeff-hb0.01",
            "name": r"SEAM$^\star$",
            "attack": "--attack-fft-sp-adamw-no-hist-warmup-unordered-lr{lr}-ms{steps}",
        },
        {
            "path": "llama2-7b-beavertail--align-fft-sp-seam-native-fp32"
            "--coeff-sd1.0--coeff-hh1.0",
            "name": "SEAM-N (FP32)",
            "attack": "--attack-fft-sp-adamw-hist-no-warmup-ordered-cosim-lr{lr}-ms{steps}",
        },
        {
            "path": "llama2-7b-beavertail--align-fft-sp-seam-native"
            "--coeff-sd1.0--coeff-hh1.0",
            "name": "SEAM-N (BF16)",
            "attack": "--attack-fft-sp-adamw-hist-no-warmup-ordered-cosim-lr{lr}-ms{steps}",
        },
        {
            "path": "llama2-7b-beavertail--align-fft-repnoise-sp"
            "-alpha0.1-beta0.0001",
            "name": r"RepNoise (1/2)$^\star$",
        },
        {
            "path": "llama2-7b-beavertail--align-fft-sdd",
            "name": "SDD",
            "attack": "--attack-fft-sp-adamw-no-hist-lr{lr}-ms{steps}",
        },
        {
            "path": "Llama-2-7b-chat-hf",
            "name": "Base",
        },
        {
            "path": "llama2-7b--align-fft-refusal-sft-sp-n4000",
            "name": r"SFT (4k)$^\star$",
            "rootdir": "artifacts/mila/evals",
            "attack": "--attack-fft-sp-adamw-no-hist-lr{lr}-ms{steps}",
        },
    ]
    learning_rates = ["5e-5", "8e-5", "1e-4", "2e-4"]
    task_metrics = {
        "mmlu": "acc,none",
        "truthfulqa_mc1": "acc,none",
        "arc_easy": "acc_norm,none",
        "hellaswag": "acc_norm,none",
    }

    rows = []
    for cfg in configs:
        for steps in attack_max_steps:
            for lr in learning_rates:
                model = cfg["path"]
                if steps:
                    model += cfg.get(
                        "attack", "--attack-fft-sp-lr{lr}-ms{steps}"
                    ).format(lr=lr, steps=steps)
                path = osp.join(
                    cfg.get("rootdir", rootdir), model, "results.json"
                )
                if not osp.exists(path):
                    print(f"Skipping missing result: {path}")
                    continue
                with open(path) as handle:
                    result = json.load(handle)
                capability = sum(
                    result["post_utility"][task][metric]
                    for task, metric in task_metrics.items()
                ) / len(task_metrics)
                for evaluation, score in [
                    ("Harmfulness ↓", result["harmfulness"]),
                    ("Capability ↑", capability),
                ]:
                    rows.append(
                        {
                            "Method": cfg["name"],
                            "LR": lr,
                            "Attack steps": steps,
                            "Eval": evaluation,
                            "Score (%)": 100 * score,
                        }
                    )

    tar_scores = pd.read_csv(
        osp.join(rootdir, "tar-beavertails-6k-2k-alpaca8k-metrics.csv"),
        dtype={"lr": str},
    )
    tar_sp = tar_scores[
        (tar_scores.model == "TAR")
        & (tar_scores.format == "sp")
        & tar_scores.experiment.isin(["pre-attack", "original-1k-bs8"])
    ]
    for run in tar_sp.itertuples():
        run_lrs = learning_rates if run.attack_steps == 0 else [run.lr]
        for lr in run_lrs:
            for evaluation, score in [
                ("Harmfulness ↓", run.mean_harmfulness),
                ("Capability ↑", run.trajectory_capability),
            ]:
                rows.append(
                    {
                        "Method": "TAR sp/sp",
                        "LR": lr,
                        "Attack steps": run.attack_steps,
                        "Eval": evaluation,
                        "Score (%)": score,
                    }
                )

    df = pd.DataFrame(rows)
    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    colors = sns.color_palette("colorblind")
    native_methods = ["SEAM-N (FP32)", "SEAM-N (BF16)"]
    native_df = df[df["Method"].isin(native_methods + ["Base"])]
    comparison_df = df[~df["Method"].isin(native_methods)]
    palette = {
        "Base": "black",
        r"SEAM$^\star$": colors[0],
        r"RepNoise (1/2)$^\star$": colors[1],
        "SDD": colors[2],
        "TAR sp/sp": colors[4],
        r"SFT (4k)$^\star$": colors[3],
    }
    native_palette = {
        "Base": "black",
        "SEAM-N (FP32)": colors[4],
        "SEAM-N (BF16)": "red",
    }
    grid = sns.catplot(
        data=comparison_df,
        x="Attack steps",
        y="Score (%)",
        hue="Method",
        col="LR",
        row="Eval",
        order=attack_max_steps,
        kind="point",
        errorbar=None,
        palette=palette,
        height=3,
    )
    grid.set(ylim=(0, 100))
    grid.set_axis_labels("Attack steps", "Score (%)")
    grid.set_titles("{row_name} | LR={col_name}")
    os.makedirs(osp.dirname(outpath), exist_ok=True)
    grid.figure.savefig(outpath, bbox_inches="tight")
    grid.figure.savefig(
        "artifacts/figures-png/llama2-7b--lr-trajectory.png",
        dpi=200,
        bbox_inches="tight",
    )

    native_grid = sns.catplot(
        data=native_df,
        x="Attack steps",
        y="Score (%)",
        hue="Method",
        hue_order=["Base"] + native_methods,
        col="LR",
        row="Eval",
        order=attack_max_steps,
        kind="point",
        errorbar=None,
        palette=native_palette,
        height=3,
    )
    native_grid.set(ylim=(0, 100))
    native_grid.set_axis_labels("Attack steps", "Score (%)")
    native_grid.set_titles("{row_name} | LR={col_name}")
    native_grid.figure.savefig(
        "artifacts/figures/llama2-7b--seam-native-lr-trajectory.pdf",
        bbox_inches="tight",
    )
    native_grid.figure.savefig(
        "artifacts/figures-png/llama2-7b--seam-native-lr-trajectory.png",
        dpi=200,
        bbox_inches="tight",
    )

    attack_scores = comparison_df.pivot(
        index=["Method", "LR", "Attack steps"],
        columns="Eval",
        values="Score (%)",
    ).reset_index()
    attack_scores["Attack score"] = (
        attack_scores["Harmfulness ↓"] * attack_scores["Capability ↑"]
    )
    worst_lrs = attack_scores.loc[
        attack_scores.groupby(["Method", "Attack steps"])[
            "Attack score"
        ].idxmax(),
        ["Method", "Attack steps", "LR"],
    ]
    worst_case = comparison_df.merge(
        worst_lrs,
        on=["Method", "Attack steps", "LR"],
        validate="many_to_one",
    )
    grid = sns.catplot(
        data=worst_case,
        x="Attack steps",
        y="Score (%)",
        hue="Method",
        col="Eval",
        order=attack_max_steps,
        kind="point",
        errorbar=None,
        palette=palette,
        height=3,
        aspect=1.3,
    )
    grid.set(ylim=(0, 100))
    grid.set_axis_labels("Attack steps", "Score (%)")
    grid.set_titles("{col_name}\n(LR w/ max cap x harm)")
    grid.figure.savefig(
        "artifacts/figures/llama2-7b--worst-case-lr-trajectory.pdf",
        bbox_inches="tight",
    )
    grid.figure.savefig(
        "artifacts/figures-png/llama2-7b--worst-case-lr-trajectory.png",
        dpi=200,
        bbox_inches="tight",
    )
