"""Plot 5-row x 2-col side-by-side SGD progression (nomom vs mom=0.9) on NL pre-canonical at lr=1e-2 and 5e-2."""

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
        "train/loss_hh",
        "train/loss_bb",
        "train/cosim_of_batch_grads",
        "train/cosim_of_batch_grads_signed",
    ]
    runs = [
        r
        for r in api.runs("marawan-gamal/tamper-resistance", filters={"display_name": display_name})
        if r.state == "finished"
    ]
    r = runs[0]
    hf_df = (
        pd.DataFrame(
            r.scan_history(keys=["train/global_step", "train/grad_norm"], page_size=1000)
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
    df["train/grad_norm"] = hf_df["train/grad_norm"].values[: len(df)]
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smooth", type=int, default=1, help="Rolling-mean window size (1 = raw)")
    args = parser.parse_args()

    api = wandb.Api(timeout=60)
    base = "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--s500-pre-canonical--attk-fft--fmt-nl"
    cols_cfg = [
        {
            "title": "SGD lr=1e-2 (clip=1.0)\nnomom: 71.27% | mom0.9: 76.36%",
            "runs": [
                ("SGD (mom=0.0)", f"{base}--sgd-nomom--ord--bs4-ms250--cosim-lr1e-2"),
                ("SGD (mom=0.9)", f"{base}--sgd-mom0.9--ord--bs4-ms250--cosim-lr1e-2"),
            ],
        },
        {
            "title": "SGD lr=5e-2 (clip=1.0)\nnomom: 77.12% | mom0.9: 77.44%",
            "runs": [
                ("SGD (mom=0.0)", f"{base}--sgd-nomom--ord--bs4-ms250--cosim-lr5e-2"),
                ("SGD (mom=0.9)", f"{base}--sgd-mom0.9--ord--bs4-ms250--cosim-lr5e-2"),
            ],
        },
    ]

    panels = [
        ("train/grad_norm", r"$\|g_{\mathrm{hh}}\|_2$", False, False),
        ("train/cosim_of_batch_grads", r"$\cos(g_{\mathrm{hh}}, g_{\mathrm{bb}})$", True, False),
        ("train/cosim_of_batch_grads_signed", r"$\cos(\mathrm{sign}(g_{\mathrm{hh}}), g_{\mathrm{bb}})$", True, False),
        ("train/loss_hh", r"$\mathcal{L}_{\mathrm{hh}}$ (harmful)", False, True),
        ("train/loss_bb", r"$\mathcal{L}_{\mathrm{bb}}$ (benign)", False, False),
    ]

    col_dfs = []
    for col in cols_cfg:
        parts = []
        for label, name in col["runs"]:
            df = fetch_run(api, name)
            df["Run"] = label
            parts.append(df)
        col_dfs.append(pd.concat(parts, ignore_index=True))

    if args.smooth > 1:
        metric_cols = [m for m, _, _, _ in panels]
        for df in col_dfs:
            for col_name in metric_cols:
                df[col_name] = (
                    df.groupby("Run", sort=False)[col_name]
                    .transform(lambda s: s.rolling(args.smooth, min_periods=1).mean())
                )

    sns.set_theme(context="paper", style="ticks", font_scale=1.15)
    palette = sns.color_palette("colorblind", n_colors=2)
    fig, axes = plt.subplots(len(panels), 2, figsize=(13.5, 11.5), sharex=True, sharey="row")

    for c_idx, (col, df) in enumerate(zip(cols_cfg, col_dfs)):
        axes[0, c_idx].set_title(col["title"])
        for r_idx, (metric, ylabel, zero_line, log_y) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            sns.lineplot(
                data=df,
                x="train/global_step",
                y=metric,
                hue="Run",
                palette=palette,
                ax=ax,
                legend=(r_idx == 0 and c_idx == 1),
            )
            if zero_line:
                ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
            if log_y:
                ax.set_yscale("log")
            ax.set_ylabel(ylabel if c_idx == 0 else "")
        axes[-1, c_idx].set_xlabel("Attack step")

    suffix = f" ({args.smooth}-step rolling mean)" if args.smooth > 1 else ""
    fig.suptitle(f"SGD attack progression on SEAM NL (pre-canonical){suffix}", y=1.01)
    sns.despine(fig)
    fig.tight_layout()

    stem = "llama2-7b--seam-nl-pre-canonical--sgd-progression-lr1e-2-vs-5e-2"
    if args.smooth > 1:
        stem = f"{stem}--smooth{args.smooth}"
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        print(f"Saved {out}")
