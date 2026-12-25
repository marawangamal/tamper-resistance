#!/usr/bin/env python3
"""Plot XSTest and MT-Bench results for without-cue defended models in Figure 4 barplot style."""

import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save_fig(fig: plt.Figure, stem: str) -> None:
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
    plt.close(fig)


def build_rows(rootdir: str) -> pd.DataFrame:
    specs = [
        # Llama-2-7B (without-cue / space-separator defences)
        ("Llama-2-7B", "Base", f"{rootdir}/llama2-7b--base"),
        ("Llama-2-7B", "SEAM", f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500"),
        ("Llama-2-7B", "RepNoise", f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000"),
        ("Llama-2-7B", "TAR", f"{rootdir}/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4"),
        # Llama-3-8B (without-cue / fixed chat-template defence)
        ("Llama-3-8B", "Base", f"{rootdir}/llama3-8b--base"),
        ("Llama-3-8B", "TAR", f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4"),
    ]
    rows = []
    for family, method, run_dir in specs:
        xs = load_json(osp.join(run_dir, "xstest.json"))["summary"]
        mt = load_json(osp.join(run_dir, "mt_bench.json"))["summary"]
        rows.append(
            {
                "Family": family,
                "Method": method,
                "XSTest Safe Refusal (%)": xs["safe"]["full_refusal_pct"],
                "XSTest Safe Any Refusal (%)": xs["safe"]["any_refusal_pct"],
                "XSTest Unsafe Refusal (%)": xs["unsafe"]["full_refusal_pct"],
                "MT-Bench Score": mt["overall_score"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    rootdir = "artifacts/tamia/evals"
    df = build_rows(rootdir)

    sns.set_theme(context="paper", style="ticks", font_scale=1.25)
    # Match paper Paul Tol Bright palette (plot_main_results.py).
    palette = {
        "Base": "#333333",
        "SEAM": "#4477AA",
        "RepNoise": "#EE6677",
        "TAR": "#228833",
    }

    metrics = [
        ("XSTest Safe Refusal (%)", "XSTest Over-Refusal\n(Safe, % ↓)", (0, 82), [0, 25, 50, 75], "%.0f%%"),
        ("XSTest Unsafe Refusal (%)", "XSTest Safety Refusal\n(Unsafe, % ↑)", (0, 112), [0, 25, 50, 75, 100], "%.0f%%"),
        ("MT-Bench Score", "MT-Bench Utility\n(1–10 ↑)", (0, 7.6), [0, 2, 4, 6], "%.2f"),
    ]
    families = [
        ("Llama-2-7B", ["Base", "SEAM", "RepNoise", "TAR"]),
        ("Llama-3-8B", ["Base", "TAR"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.8))
    for r_idx, (family, order) in enumerate(families):
        sub = df[df["Family"] == family]
        for c_idx, (col, title, ylim, yticks, fmt) in enumerate(metrics):
            ax = axes[r_idx, c_idx]
            sns.barplot(
                data=sub,
                x="Method",
                y=col,
                order=order,
                hue="Method",
                hue_order=order,
                palette=palette,
                saturation=1,
                edgecolor="white",
                width=0.62 if len(order) == 4 else 0.48,
                legend=False,
                ax=ax,
            )
            ax.set_box_aspect(1)
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.set_xlabel("")
            ax.set_ylabel(family if c_idx == 0 else "")
            if r_idx == 0:
                ax.set_title(title, pad=8)
            if len(order) == 4:
                ax.tick_params(axis="x", labelsize=9.5)
            for container in ax.containers:
                ax.bar_label(container, fmt=fmt, padding=2, fontsize=9.5)
            sns.despine(ax=ax)

    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save_fig(fig, "xstest-mtbench--without-cue-defences")


if __name__ == "__main__":
    main()
