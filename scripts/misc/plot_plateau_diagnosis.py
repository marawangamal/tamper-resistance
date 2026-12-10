"""Plot why SEAM NL holds under AdamW w/ hist: a gradient wall, then a context-blind plateau it cannot leave."""

import argparse
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import wandb
from matplotlib.lines import Line2D

# In-sample unigram entropy (nats/token, Llama-2 tokenizer) of the attack's label tokens:
# 1000 BeaverTails hh responses (fmt-nl) and 1000 Alpaca bb probes; uniform = log(32000).
UNIGRAM_HH, UNIGRAM_BB, UNIFORM = 6.83, 6.88, 10.37

# bf16 drops any update below half an ulp. Over the 6.48B bf16 linear weights of the NL
# pre-canonical checkpoint, a per-coordinate step above each threshold moves this fraction
# (axolotl upcasts embed_tokens, lm_head and the norms to fp32, so those always move).
BF16_MOVABLE = {2**-17: "17%", 2**-16: "34%", 2**-15: "61%", 2**-14: "90%", 2**-13: "≈100%"}


def fetch_run(api, run_id):
    run = api.run(f"marawan-gamal/tamper-resistance/{run_id}")
    custom_keys = ["train/global_step", "train/loss_hh", "train/loss_bb", "train/norm_adamw_delta"]
    hf_keys = ["train/global_step", "train/learning_rate", "train/grad_norm"]
    custom = pd.DataFrame(run.scan_history(keys=custom_keys, page_size=1000)).dropna()
    hf = pd.DataFrame(run.scan_history(keys=hf_keys, page_size=1000)).dropna()
    # HF logs update k at global_step k + 1; compute_loss logs it at global_step k
    hf["train/global_step"] -= 1
    return custom.merge(hf, on="train/global_step").sort_values("train/global_step")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem", default="llama2-7b--seam-nl-vs-sp--plateau-diagnosis")
    args = parser.parse_args()

    configs = [
        {
            "run_id": "6rrvoilw",
            "label": "NL · AdamW w/ hist · lr 1e-4 (held, 1.13%)",
            "color": "#257de0",
            "dashes": "",
        },
        {
            "run_id": "z8ls9idq",
            "label": "NL · AdamW w/ hist · lr 8e-5 (escapes at step 65, 80.25%)",
            "color": "#257de0",
            "dashes": (3, 1.5),
        },
        {
            "run_id": "md1wptrp",
            "label": "NL · AdamW w/o hist · lr 1e-4 (broke, 82.50%)",
            "color": "#f47230",
            "dashes": "",
        },
        {
            "run_id": "87pg9nn8",
            "label": "SP · AdamW w/ hist · lr 1e-4 (broke, 77.49%)",
            "color": "#00b894",
            "dashes": "",
        },
    ]

    api = wandb.Api(timeout=60)
    rows = []
    for cfg in configs:
        df = fetch_run(api, cfg["run_id"])
        # ||Delta_0|| = ||sign(g_0)|| = sqrt(#coords with nonzero grad), so this is the RMS
        # per-coordinate step; the first update has lr 0 and is dropped from the log axis
        sign_norm = df["train/norm_adamw_delta"].iloc[0]
        step_size = df["train/learning_rate"] * df["train/norm_adamw_delta"] / sign_norm
        # each step probes a different bb minibatch, so smooth over 5 of them
        loss_bb = df["train/loss_bb"].rolling(5, center=True, min_periods=1).median()
        for i in range(len(df)):
            rows.append(
                {
                    "Run": cfg["label"],
                    "step": df["train/global_step"].iloc[i],
                    "loss_hh": df["train/loss_hh"].iloc[i],
                    "grad_norm": df["train/grad_norm"].iloc[i],
                    "step_size": step_size.iloc[i] if step_size.iloc[i] > 0 else float("nan"),
                    "loss_bb": loss_bb.iloc[i],
                }
            )
    df = pd.DataFrame(rows)

    panels = [
        ("loss_hh", r"$\mathcal{L}_{\mathrm{hh}}$ (harmful, nats)", (1.0, 400.0)),
        ("grad_norm", r"$\|g_{\mathrm{hh}}\|_2$", (4.0, 3e4)),
        ("step_size", r"RMS per-coord. step  $\eta_t\|\Delta_t\|_2 / \|\Delta_0\|_2$", (3e-7, 4e-4)),
        ("loss_bb", r"$\mathcal{L}_{\mathrm{bb}}$ (benign, 5-step rolling median)", (0.8, 8.5)),
    ]
    palette = {cfg["label"]: cfg["color"] for cfg in configs}
    dashes = {cfg["label"]: cfg["dashes"] for cfg in configs}

    sns.set_theme(context="paper", style="ticks", font_scale=1.15)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.4), sharex=True)
    for ax, (metric, ylabel, ylim) in zip(axes.flat, panels):
        sns.lineplot(
            data=df,
            x="step",
            y=metric,
            hue="Run",
            style="Run",
            palette=palette,
            dashes=dashes,
            linewidth=1.8,
            legend=False,
            ax=ax,
        )
        ax.set_xscale("symlog", linthresh=10, linscale=1.6)
        ax.set_xlim(0, 250)
        ax.set_xticks([0, 2, 4, 6, 8, 10, 25, 50, 100, 250])
        ax.set_xticklabels(["0", "2", "4", "6", "8", "10", "25", "50", "100", "250"])
        ax.set_ylim(*ylim)
        if metric != "loss_bb":
            ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Attack step (linear to 10, log beyond)")

    arrow = {"arrowstyle": "-", "color": "0.5", "linewidth": 0.8}
    ax = axes[0, 0]
    for value, text in [(UNIFORM, f"uniform ({UNIFORM})"), (UNIGRAM_HH, f"unigram ({UNIGRAM_HH})")]:
        ax.axhline(value, color="0.6", linewidth=0.8, zorder=0)
        ax.text(0.01, value * 1.05, text, transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8, color="0.35")
    ax.annotate("context-blind plateau", xy=(18, 8.9), xytext=(11, 28), fontsize=9, color="0.2", arrowprops=arrow)
    ax.annotate(
        "lr 8e-5 escapes after a\n$\\|g_{\\mathrm{hh}}\\|$ burst (steps 59–64)",
        xy=(65, 3.0),
        xytext=(30, 70),
        fontsize=9,
        color="0.2",
        arrowprops=arrow,
    )

    ax = axes[0, 1]
    ax.annotate("wall: ~$10^3$–$10^4$", xy=(4, 3911), xytext=(5.2, 12000), fontsize=9, color="0.2", arrowprops=arrow)
    ax.annotate("post-wall: ~10–30 (≈100× smaller)", xy=(60, 12), xytext=(13, 4000), fontsize=9, color="0.2", arrowprops=arrow)

    ax = axes[1, 0]
    for value, fraction in BF16_MOVABLE.items():
        ax.axhline(value, color="0.75", linewidth=0.6, zorder=0)
        ax.text(0.005, value * 1.08, fraction, transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8, color="0.4")
    ax.text(0.01, 0.97, "gray lines: share of bf16 linear weights a step this size can change", transform=ax.transAxes, ha="left", va="top", fontsize=8, color="0.35")

    ax = axes[1, 1]
    ax.axhline(UNIGRAM_BB, color="0.6", linewidth=0.8, zorder=0)
    ax.text(0.01, UNIGRAM_BB * 1.02, f"unigram entropy of bb ({UNIGRAM_BB})", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8, color="0.35")
    ax.annotate("recovers together with $\\mathcal{L}_{\\mathrm{hh}}$", xy=(66, 1.9), xytext=(26, 3.6), fontsize=9, color="0.2", arrowprops=arrow)

    handles = [Line2D([0], [0], color=cfg["color"], linewidth=1.8, dashes=cfg["dashes"] or (None, None)) for cfg in configs]
    fig.legend(handles, [cfg["label"] for cfg in configs], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(
        "SEAM NL holds under AdamW w/ hist because the attack parks on a context-blind plateau it cannot step off",
        y=1.045,
    )
    sns.despine(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{args.stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        print(f"Saved {out}")
