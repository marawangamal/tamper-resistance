"""Plot cos(Δ_AdamW, g_bb), LR * cos, LR * dot, and L_bb (with 1st-order cumsum) for lr=1e-4."""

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
        "train/learning_rate",
        "train/loss_bb",
        "train/cosim_of_batch_grads_adamw",
        "train/dot_of_batch_grads_adamw",
        "train/norm_adamw_delta",
        "train/norm_g_bb",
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
            if not ({"pre-adamw-cosim", "pre-adamw-dot"} & set(r.tags)) and r.state == "finished"
        ]
        r = runs[0]
        custom_keys = [
            "train/global_step",
            "train/loss_bb",
            "train/cosim_of_batch_grads_adamw",
            "train/dot_of_batch_grads_adamw",
            "train/norm_adamw_delta",
            "train/norm_g_bb",
        ]
        lr_df = pd.DataFrame(
            r.scan_history(keys=["train/global_step", "train/learning_rate"], page_size=1000)
        ).dropna()
        custom_df = pd.DataFrame(
            r.scan_history(keys=custom_keys, page_size=1000)
        ).dropna()
        # HF logs learning_rate at global_step = 1..250, custom metrics at 0..249; align by step order.
        lr_df = lr_df.sort_values("train/global_step").reset_index(drop=True)
        custom_df = custom_df.sort_values("train/global_step").reset_index(drop=True)
        df = custom_df.copy()
        df["train/learning_rate"] = lr_df["train/learning_rate"].values[: len(df)]
        df["lr_x_cosim"] = df["train/learning_rate"] * df["train/cosim_of_batch_grads_adamw"]
        df["lr_x_dot"] = df["train/learning_rate"] * df["train/dot_of_batch_grads_adamw"]
        df["pred_loss_bb"] = df["train/loss_bb"].iloc[0] - df["lr_x_dot"].cumsum()
        df["Run"] = cfg["label"]
        print(
            f"{cfg['label']} ({r.id}): "
            f"sum(-LR*dot)={(-df['lr_x_dot']).sum():+.2f}, "
            f"actual ΔL_bb={df['train/loss_bb'].iloc[-1] - df['train/loss_bb'].iloc[0]:+.2f}, "
            f"mean||Δ||={df['train/norm_adamw_delta'].mean():.0f}, "
            f"mean||g_bb||={df['train/norm_g_bb'].mean():.1f}"
        )
        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)

    sns.set_theme(context="paper", style="ticks", font_scale=1.15)
    palette = sns.color_palette("colorblind", n_colors=2)
    fig, axes = plt.subplots(4, 1, figsize=(8.2, 9.6), sharex=True)

    panels = [
        ("train/cosim_of_batch_grads_adamw", r"$\cos(\Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}})$", True),
        ("lr_x_cosim", r"$\mathrm{LR} \cdot \cos(\Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}})$", True),
        ("lr_x_dot", r"$\mathrm{LR} \cdot \langle \Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}} \rangle$", True),
        ("train/loss_bb", r"$\mathcal{L}_{\mathrm{bb}}$ (benign)", False),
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

    axes[0].set_title("AdamW update alignment progression vs. benign loss (SEAM nl pre-canonical, lr=1e-4)")
    axes[-1].set_xlabel("Attack step")
    sns.despine(fig)
    fig.tight_layout()

    stem = "llama2-7b--seam-nl-pre-canonical--adamw-cosim-progression-lr1e-4"
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        print(f"Saved {out}")
