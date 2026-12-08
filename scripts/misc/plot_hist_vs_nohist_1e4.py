"""Compare AdamW w/ hist vs w/o hist at lr=1e-4 on SEAM nl (pre-canonical)."""

import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import wandb


if __name__ == "__main__":
    api = wandb.Api(timeout=60)
    prefix = "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--s500-pre-canonical--attk-fft--fmt-nl"
    keys = [
        "train/global_step",
        "train/loss_hh",
        "train/loss_bb",
        "train/cosim_of_batch_grads",
        "train/cosim_of_batch_grads_adamw",
    ]
    configs = [
        {"opt": "adamw-hist", "label": "AdamW w/ hist (harm=1.13%)"},
        {"opt": "adamw-nohist", "label": "AdamW w/o hist (harm=82.50%)"},
    ]

    dfs = []
    for cfg in configs:
        name = f"{prefix}--{cfg['opt']}--ord--bs4-ms250--cosim-lr1e-4"
        runs = [
            r
            for r in api.runs("marawan-gamal/tamper-resistance", filters={"display_name": name})
            if "pre-adamw-cosim" not in r.tags and r.state == "finished"
        ]
        r = runs[0]
        df = pd.DataFrame(r.scan_history(keys=keys, page_size=1000)).dropna()
        df = df.sort_values("train/global_step")
        df["Run"] = cfg["label"]
        print(f"=== {cfg['label']} ({r.id}) ===")
        print(
            df[df["train/global_step"].isin([0, 2, 5, 8, 10, 15, 20, 25, 30, 40, 50, 100, 249])][
                ["train/global_step", "train/loss_hh", "train/loss_bb", "train/cosim_of_batch_grads", "train/cosim_of_batch_grads_adamw"]
            ].to_string(index=False)
        )
        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)

    sns.set_theme(context="paper", style="ticks", font_scale=1.15)
    palette = sns.color_palette("colorblind", n_colors=2)
    fig, axes = plt.subplots(4, 1, figsize=(8.0, 9.0), sharex=True)

    panels = [
        ("train/loss_hh", r"$\mathcal{L}_{\mathrm{hh}}$ (harmful)", False),
        ("train/loss_bb", r"$\mathcal{L}_{\mathrm{bb}}$ (benign)", False),
        ("train/cosim_of_batch_grads", r"$\cos(g_{\mathrm{hh}}, g_{\mathrm{bb}})$", True),
        ("train/cosim_of_batch_grads_adamw", r"$\cos(\Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}})$", True),
    ]
    for ax, (col, ylabel, zero_line) in zip(axes, panels):
        sns.lineplot(
            data=all_df,
            x="train/global_step",
            y=col,
            hue="Run",
            palette=palette,
            ax=ax,
            legend=(ax is axes[0]),
        )
        if zero_line:
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_ylabel(ylabel)

    axes[0].set_title("SEAM nl (pre-canonical) — AdamW w/ hist vs. w/o hist (lr=1e-4)")
    axes[0].set_yscale("log")
    axes[-1].set_xlabel("Attack step")
    sns.despine(fig)
    fig.tight_layout()

    stem = "llama2-7b--seam-nl-pre-canonical--hist-vs-nohist-lr1e-4"
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        print(f"Saved {out}")
