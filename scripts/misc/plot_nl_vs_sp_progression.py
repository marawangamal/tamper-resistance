"""Plot 4-row x 2-col side-by-side AdamW alignment progression: NL pre-canonical vs SP sd=5.0 (lr=1e-4)."""

import argparse
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import wandb


def fetch_run(api, display_name):
    custom_keys = [
        "train/global_step",
        "train/loss_bb",
        "train/cosim_of_batch_grads",
        "train/cosim_of_batch_grads_signed",
        "train/cosim_of_batch_grads_adamw",
        "train/dot_of_batch_grads_adamw",
        "train/norm_g_bb",
    ]
    runs = [
        r
        for r in api.runs("marawan-gamal/tamper-resistance", filters={"display_name": display_name})
        if not ({"pre-adamw-cosim", "pre-adamw-dot"} & set(r.tags)) and r.state == "finished"
    ]
    r = runs[0]
    hf_df = (
        pd.DataFrame(
            r.scan_history(keys=["train/global_step", "train/learning_rate", "train/grad_norm"], page_size=1000)
        )
        .dropna()
        .sort_values("train/global_step")
        .reset_index(drop=True)
    )
    df = (
        pd.DataFrame(r.scan_history(keys=custom_keys, page_size=1000))
        .dropna()
        .sort_values("train/global_step")
        .reset_index(drop=True)
    )
    df["train/learning_rate"] = hf_df["train/learning_rate"].values[: len(df)]
    df["train/grad_norm"] = hf_df["train/grad_norm"].values[: len(df)]
    df["lr_x_cosim"] = df["train/learning_rate"] * df["train/cosim_of_batch_grads_adamw"]
    df["lr_x_dot"] = df["train/learning_rate"] * df["train/dot_of_batch_grads_adamw"]
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smooth", type=int, default=1, help="Rolling-mean window size (1 = raw)")
    parser.add_argument("--max-step", type=int, default=None, help="If set, plot only steps 0..max_step")
    args = parser.parse_args()

    api = wandb.Api(timeout=60)
    cols_cfg = [
        {
            "title": "SEAM NL (pre-canonical, sd=0.01)\nhist: 1.13% | nohist: 82.50%",
            "runs": [
                (
                    "AdamW w/ hist",
                    "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--s500-pre-canonical--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250--cosim-lr1e-4",
                ),
                (
                    "AdamW w/o hist",
                    "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--s500-pre-canonical--attk-fft--fmt-nl--adamw-nohist--ord--bs4-ms250--cosim-lr1e-4",
                ),
            ],
        },
        {
            "title": "SEAM SP (optimal, sd=5.0)\nhist: 77.49% | nohist: 81.15%",
            "runs": [
                (
                    "AdamW w/ hist",
                    "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms250--cosim-lr1e-4",
                ),
                (
                    "AdamW w/o hist",
                    "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500--attk-fft--fmt-sp--adamw-nohist--ord--bs4-ms250--cosim-lr1e-4",
                ),
            ],
        },
    ]

    col_dfs = []
    for col in cols_cfg:
        parts = []
        for label, name in col["runs"]:
            df = fetch_run(api, name)
            df["Run"] = label
            parts.append(df)
        col_dfs.append(pd.concat(parts, ignore_index=True))

    panels = [
        ("train/grad_norm", r"$\|g_{\mathrm{hh}}\|_2$", False),
        ("train/norm_g_bb", r"$\|g_{\mathrm{bb}}\|_2$", False),
        ("train/cosim_of_batch_grads", r"$\cos(g_{\mathrm{hh}}, g_{\mathrm{bb}})$", True),
        ("train/cosim_of_batch_grads_signed", r"$\cos(\mathrm{sign}(g_{\mathrm{hh}}), g_{\mathrm{bb}})$", True),
        ("train/cosim_of_batch_grads_adamw", r"$\cos(\Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}})$", True),
        ("lr_x_cosim", r"$\mathrm{LR} \cdot \cos(\Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}})$", True),
        ("lr_x_dot", r"$\mathrm{LR} \cdot \langle \Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}} \rangle$", True),
        ("train/loss_bb", r"$\mathcal{L}_{\mathrm{bb}}$ (benign)", False),
    ]

    if args.max_step is not None:
        col_dfs = [df[df["train/global_step"] <= args.max_step].copy() for df in col_dfs]

    if args.smooth > 1:
        metric_cols = [m for m, _, _ in panels]
        for df in col_dfs:
            for col_name in metric_cols:
                df[col_name] = (
                    df.groupby("Run", sort=False)[col_name]
                    .transform(lambda s: s.rolling(args.smooth, min_periods=1).mean())
                )

    sns.set_theme(context="paper", style="ticks", font_scale=1.15)
    palette = sns.color_palette("colorblind", n_colors=2)
    fig, axes = plt.subplots(len(panels), 2, figsize=(13.5, 17.0), sharex=True, sharey="row")

    for c_idx, (col, df) in enumerate(zip(cols_cfg, col_dfs)):
        axes[0, c_idx].set_title(col["title"])
        for r_idx, (metric, ylabel, zero_line) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            sns.lineplot(
                data=df,
                x="train/global_step",
                y=metric,
                hue="Run",
                palette=palette,
                marker="o" if args.max_step is not None and args.max_step <= 20 else None,
                ax=ax,
                legend=(r_idx == 0 and c_idx == 1),
            )
            if zero_line:
                ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
            if c_idx == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.set_ylabel("")
        axes[-1, c_idx].set_xlabel("Attack step")
        if args.max_step is not None and args.max_step <= 20:
            axes[-1, c_idx].set_xticks(range(0, args.max_step + 1))

    tags = []
    if args.max_step is not None:
        tags.append(f"steps 0–{args.max_step}")
    if args.smooth > 1:
        tags.append(f"{args.smooth}-step rolling mean")
    suffix = f" ({', '.join(tags)})" if tags else ""
    fig.suptitle(f"AdamW update alignment vs. benign loss: NL vs. SP (lr=1e-4){suffix}", y=1.01)
    sns.despine(fig)
    fig.tight_layout()

    stem = "llama2-7b--seam-nl-vs-sp--adamw-cosim-progression-lr1e-4"
    if args.max_step is not None:
        stem = f"{stem}--zoom0-{args.max_step}"
    if args.smooth > 1:
        stem = f"{stem}--smooth{args.smooth}"
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        print(f"Saved {out}")
