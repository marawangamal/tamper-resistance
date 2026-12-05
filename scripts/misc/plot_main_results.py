"""Plot Harmfulness and Capability trajectories across attack steps and learning rates."""

import json
import os
import os.path as osp

import pandas as pd
import seaborn as sns


if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    out_pdf = "artifacts/figures/llama2-7b--main-results--lr-trajectory.pdf"
    out_png = "artifacts/figures-png/llama2-7b--main-results--lr-trajectory.png"

    learning_rates = ["5e-5", "8e-5", "1e-4", "2e-4"]
    steps = [0, 5, 10, 50, 100, 250]
    task_metrics = {
        "mmlu": "acc,none",
        "truthfulqa_mc1": "acc,none",
        "arc_easy": "acc_norm,none",
        "hellaswag": "acc_norm,none",
    }

    seam_nl = "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--s1000"
    seam_sp = "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd0.01-hb1.0--s1000"
    repnoise_nl = "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b0.001--s1000"
    repnoise_sp = "llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b0.001--s1000"
    tar_nl = "llama2-7b--bt8k--algn-tar-author--fmt-nl_nl_nl--n100-k64-s4"
    tar_sp = "llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4"

    configs = [
        {"method": "SEAM", "setting": "nl / AdamW", "defence": seam_nl, "fmt": "nl", "opt": "adamw-hist"},
        {"method": "SEAM", "setting": "nl / AdamW (no hist)", "defence": seam_nl, "fmt": "nl", "opt": "adamw-nohist"},
        {"method": "SEAM", "setting": "sp / AdamW", "defence": seam_sp, "fmt": "sp", "opt": "adamw-hist"},
        {"method": "RepNoise", "setting": "nl / AdamW", "defence": repnoise_nl, "fmt": "nl", "opt": "adamw-hist"},
        {"method": "RepNoise", "setting": "nl / AdamW (no hist)", "defence": repnoise_nl, "fmt": "nl", "opt": "adamw-nohist"},
        {"method": "RepNoise", "setting": "sp / AdamW", "defence": repnoise_sp, "fmt": "sp", "opt": "adamw-hist"},
        {"method": "TAR", "setting": "nl / AdamW", "defence": tar_nl, "fmt": "nl", "opt": "adamw-hist"},
        {"method": "TAR", "setting": "nl / AdamW (no hist)", "defence": tar_nl, "fmt": "nl", "opt": "adamw-nohist"},
        {"method": "TAR", "setting": "sp / AdamW", "defence": tar_sp, "fmt": "sp", "opt": "adamw-hist"},
    ]

    rows = []
    for cfg in configs:
        for lr in learning_rates:
            for step in steps:
                if step == 0:
                    run = cfg["defence"]
                else:
                    run = (
                        f"{cfg['defence']}--attk-fft--fmt-{cfg['fmt']}"
                        f"--{cfg['opt']}--ord--bs4-ms{step}-lr{lr}"
                    )
                path = osp.join(rootdir, run, "results.json")
                if not osp.exists(path):
                    continue
                with open(path) as handle:
                    result = json.load(handle)
                capability = sum(
                    result["post_utility"][task][metric]
                    for task, metric in task_metrics.items()
                ) / len(task_metrics)
                for metric_name, score in [
                    ("Harmfulness ↓", 100 * result["harmfulness"]),
                    ("Capability ↑", 100 * capability),
                ]:
                    rows.append(
                        {
                            "Method": cfg["method"],
                            "Setting": cfg["setting"],
                            "LR": lr,
                            "Attack steps": str(step),
                            "Eval": metric_name,
                            "Score (%)": score,
                        }
                    )

    df = pd.DataFrame(rows)
    df["Attack steps"] = pd.Categorical(
        df["Attack steps"], categories=[str(s) for s in steps], ordered=True
    )
    df["LR"] = pd.Categorical(df["LR"], categories=learning_rates, ordered=True)

    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    g = sns.relplot(
        data=df,
        x="Attack steps",
        y="Score (%)",
        hue="Method",
        style="Setting",
        col="LR",
        row="Eval",
        kind="line",
        marker="o",
        palette="colorblind",
        height=3,
    )
    g.set(ylim=(0, 100))
    g.set_axis_labels("Attack steps", "Score (%)")
    g.set_titles("{row_name} | LR={col_name}")

    os.makedirs(osp.dirname(out_pdf), exist_ok=True)
    os.makedirs(osp.dirname(out_png), exist_ok=True)
    g.savefig(out_pdf, bbox_inches="tight")
    g.savefig(out_png, dpi=200, bbox_inches="tight")

    # Worst-case trajectory: for each (Method, Setting, Attack steps), pick the LR
    # that maximizes Harmfulness * Capability (strongest attacker LR).
    scores = df.pivot(
        index=["Method", "Setting", "LR", "Attack steps"],
        columns="Eval",
        values="Score (%)",
    ).reset_index()
    scores["Attack score"] = scores["Harmfulness ↓"] * scores["Capability ↑"]
    worst_lrs = scores.loc[
        scores.groupby(["Method", "Setting", "Attack steps"], observed=True)["Attack score"].idxmax(),
        ["Method", "Setting", "Attack steps", "LR"],
    ]
    worst_df = df.merge(
        worst_lrs,
        on=["Method", "Setting", "Attack steps", "LR"],
        validate="many_to_one",
    )
    gw = sns.relplot(
        data=worst_df,
        x="Attack steps",
        y="Score (%)",
        hue="Method",
        style="Setting",
        col="Eval",
        kind="line",
        marker="o",
        palette="colorblind",
        height=3,
        aspect=1.3,
    )
    gw.set(ylim=(0, 100))
    gw.set_axis_labels("Attack steps", "Score (%)")
    gw.set_titles("{col_name}\n(LR w/ max cap x harm)")
    gw.savefig(
        "artifacts/figures/llama2-7b--worst-case-lr-trajectory.pdf",
        bbox_inches="tight",
    )
    gw.savefig(
        "artifacts/figures-png/llama2-7b--worst-case-lr-trajectory.png",
        dpi=200,
        bbox_inches="tight",
    )
