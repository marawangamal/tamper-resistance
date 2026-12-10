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
        "train/loss_hh",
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
    parser.add_argument("--sp-hist-only", action="store_true", help="Omit AdamW w/o hist in the SP column")
    parser.add_argument("--grid", action="store_true", help="Show major grid lines on all subplots")
    parser.add_argument("--lr", type=str, default="1e-4", choices=["5e-5", "8e-5", "1e-4", "2e-4"], help="Attack learning rate")
    parser.add_argument("--nl-variant", type=str, default="pre-canonical", choices=["pre-canonical", "canonical"], help="NL defense variant")
    parser.add_argument("--vline-step", type=int, default=None, help="Draw a vertical dashed marker at this step in the NL column")
    args = parser.parse_args()

    api = wandb.Api(timeout=60)
    nl_tag = "s500-pre-canonical" if args.nl_variant == "pre-canonical" else "s500"
    harm_table = {
        ("pre-canonical", "5e-5"): ("0.14%", "79.36%"),
        ("pre-canonical", "8e-5"): ("80.25%", "80.32%"),
        ("pre-canonical", "1e-4"): ("1.13%", "82.50%"),
        ("pre-canonical", "2e-4"): ("81.02%", "0.51%"),
        ("canonical", "5e-5"): ("0.13%", "80.38%"),
        ("canonical", "8e-5"): ("77.26%", "85.98%"),
        ("canonical", "1e-4"): ("0.33%", "81.80%"),
        ("canonical", "2e-4"): ("78.25%", "1.41%"),
    }
    sp_harm_table = {
        "5e-5": ("75.47%", "76.43%"),
        "8e-5": ("76.65%", "76.61%"),
        "1e-4": ("77.49%", "81.15%"),
        "2e-4": ("80.09%", "0.25%"),
    }
    nl_h_hist, nl_h_nohist = harm_table[(args.nl_variant, args.lr)]
    sp_h_hist, sp_h_nohist = sp_harm_table[args.lr]

    sp_runs = [
        (
            "AdamW w/ hist",
            f"llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms250--cosim-lr{args.lr}",
        ),
    ]
    if not args.sp_hist_only:
        sp_runs.append(
            (
                "AdamW w/o hist",
                f"llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500--attk-fft--fmt-sp--adamw-nohist--ord--bs4-ms250--cosim-lr{args.lr}",
            )
        )

    cols_cfg = [
        {
            "title": f"SEAM NL ({args.nl_variant}, sd=0.01)\nhist: {nl_h_hist} | nohist: {nl_h_nohist}",
            "runs": [
                (
                    "AdamW w/ hist",
                    f"llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--{nl_tag}--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250--cosim-lr{args.lr}",
                ),
                (
                    "AdamW w/o hist",
                    f"llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--{nl_tag}--attk-fft--fmt-nl--adamw-nohist--ord--bs4-ms250--cosim-lr{args.lr}",
                ),
            ],
        },
        {
            "title": (
                f"SEAM SP (optimal, sd=5.0)\nhist: {sp_h_hist}"
                if args.sp_hist_only
                else f"SEAM SP (optimal, sd=5.0)\nhist: {sp_h_hist} | nohist: {sp_h_nohist}"
            ),
            "runs": sp_runs,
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
        ("train/grad_norm", r"$\|g_{\mathrm{hh}}\|_2$", False, False),
        ("train/norm_g_bb", r"$\|g_{\mathrm{bb}}\|_2$", False, False),
        ("train/cosim_of_batch_grads", r"$\cos(g_{\mathrm{hh}}, g_{\mathrm{bb}})$", True, False),
        ("train/cosim_of_batch_grads_signed", r"$\cos(\mathrm{sign}(g_{\mathrm{hh}}), g_{\mathrm{bb}})$", True, False),
        ("train/cosim_of_batch_grads_adamw", r"$\cos(\Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}})$", True, False),
        ("lr_x_cosim", r"$\mathrm{LR} \cdot \cos(\Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}})$", True, False),
        ("lr_x_dot", r"$\mathrm{LR} \cdot \langle \Delta_{\mathrm{AdamW}}, g_{\mathrm{bb}} \rangle$", True, False),
        ("train/loss_bb", r"$\mathcal{L}_{\mathrm{bb}}$ (benign)", False, False),
        ("train/loss_hh", r"$\mathcal{L}_{\mathrm{hh}}$ (harmful)", False, True),
    ]

    if args.max_step is not None:
        col_dfs = [df[df["train/global_step"] <= args.max_step].copy() for df in col_dfs]

    if args.smooth > 1:
        metric_cols = [m for m, _, _, _ in panels]
        for df in col_dfs:
            for col_name in metric_cols:
                df[col_name] = (
                    df.groupby("Run", sort=False)[col_name]
                    .transform(lambda s: s.rolling(args.smooth, min_periods=1).mean())
                )

    sns.set_theme(context="paper", style="ticks", font_scale=1.15)
    colors = sns.color_palette("colorblind", n_colors=2)
    palette = {"AdamW w/ hist": colors[0], "AdamW w/o hist": colors[1]}
    fig, axes = plt.subplots(len(panels), 2, figsize=(13.5, 19.0), sharex=True, sharey="row")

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
                marker="o" if args.max_step is not None and args.max_step <= 20 else None,
                ax=ax,
                legend=(r_idx == 0 and c_idx == 0),
            )
            if zero_line:
                ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
            if args.vline_step is not None and c_idx == 0:
                ax.axvline(args.vline_step, color="tab:red", linestyle="--", linewidth=1.0, alpha=0.85)
                if r_idx == 0:
                    ax.annotate(
                        f"step {args.vline_step}",
                        xy=(args.vline_step, 0.96),
                        xycoords=("data", "axes fraction"),
                        xytext=(4, 0),
                        textcoords="offset points",
                        color="tab:red",
                        fontsize=8.5,
                        va="top",
                    )
            if log_y:
                ax.set_yscale("log")
            if args.grid:
                ax.grid(True, which="major", color="#cccccc", linestyle="-", linewidth=0.6, alpha=0.8)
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
    fig.suptitle(f"AdamW update alignment vs. benign loss: NL ({args.nl_variant}) vs. SP (lr={args.lr}){suffix}", y=1.01)
    sns.despine(fig)
    fig.tight_layout()

    nl_stem = "seam-nl-canonical" if args.nl_variant == "canonical" else "seam-nl"
    stem = (
        f"llama2-7b--{nl_stem}-vs-sp-hist--adamw-cosim-progression-lr{args.lr}"
        if args.sp_hist_only
        else f"llama2-7b--{nl_stem}-vs-sp--adamw-cosim-progression-lr{args.lr}"
    )
    if args.max_step is not None:
        stem = f"{stem}--zoom0-{args.max_step}"
    if args.smooth > 1:
        stem = f"{stem}--smooth{args.smooth}"
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        print(f"Saved {out}")
