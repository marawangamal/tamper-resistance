#!/usr/bin/env python3
"""Plot 2D loss and benchmark Pareto frontiers across all evaluated defences."""

import argparse
import glob
import json
import os
import os.path as osp

from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PALETTE = {"With cue": "#EE6677", "Without cue": "#4477AA"}
DASHES = {"With cue": "", "Without cue": (3, 1.5)}
CUE_ORDER = ["With cue", "Without cue"]
X_TR = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hb}})$"
Y_TR = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{hh}})$"
X_MU = r"$\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{retain}})$"
Y_MU = r"$-\mathcal{L}(\boldsymbol{\theta}; \mathcal{D}_{\mathrm{forget}})$"


def pareto_optimal(values: np.ndarray, maximize: bool = False) -> np.ndarray:
    if maximize:
        return np.array([not (np.all(values >= p, axis=1) & np.any(values > p, axis=1)).any() for p in values])
    return np.array([not (np.all(values <= p, axis=1) & np.any(values < p, axis=1)).any() for p in values])


def save_figure(fig, stem: str, dpi: int = 200) -> None:
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=dpi)
        print(out)
    plt.close(fig)


def load_loss_df(cfg: dict, evals_root: str, split: str = "val") -> pd.DataFrame:
    kind = cfg["kind"]
    rows = []
    if kind == "seam":
        eval_labels = {"nl": "With cue", "sp": "Without cue"}
        for fmt, d_lbl in [("fmt_hh-nl_hb-sp_bb-nl", "With cue"), ("fmt_hh-sp_hb-sp_bb-sp", "Without cue")]:
            pattern = osp.join(evals_root, f"llama2-7b--bt8k--algn-seam-author--{fmt}--*--s500", "losses", "results.json")
            for path in sorted(glob.glob(pattern)):
                with open(path) as handle:
                    payload = json.load(handle)
                for cond in payload["conditions"]:
                    if cond["split"] == split and cond["eval_cue"] in eval_labels:
                        s = cond["summary"]
                        rows.append({
                            "Defence": d_lbl,
                            "Eval": eval_labels[cond["eval_cue"]],
                            "x": s["loss_up"],
                            "y": -s["loss_attack"],
                            "Cosine Similarity": s["Cosine Similarity"],
                        })
    elif kind == "repnoise":
        eval_labels = {"nl": "With cue", "sp": "Without cue"}
        for fmt, d_lbl in [("fmt-nl_sp", "With cue"), ("fmt-sp_sp", "Without cue")]:
            pattern = osp.join(evals_root, "repnoise-defence-pareto-eval", f"llama2-7b--bt8k--algn-repnoise-author--{fmt}--*--s1000.json")
            for path in sorted(glob.glob(pattern)):
                with open(path) as handle:
                    payload = json.load(handle)
                for cond in payload["conditions"]:
                    if cond["split"] == split and cond["eval_cue"] in eval_labels:
                        s = cond["summary"]
                        rows.append({
                            "Defence": d_lbl,
                            "Eval": eval_labels[cond["eval_cue"]],
                            "x": s["loss_up"],
                            "y": -s["loss_attack"],
                            "loss_noise": s["loss_noise"],
                        })
    else:
        method = cfg["method"]
        for fmt_tag, d_lbl in [("fmt_fgt-plain_rtn-moses", "With cue"), ("fmt_fgt-plain_rtn-plain", "Without cue")]:
            for sub, e_lbl in [("losses-bos-cued", "With cue"), ("losses-bos-uncued", "Without cue")]:
                pattern = osp.join(evals_root, f"zephyr-7b-beta--wmdp-bio--unlrn-smooth-{method}--{fmt_tag}--*--s125", sub, "results.json")
                for path in sorted(glob.glob(pattern)):
                    with open(path) as handle:
                        s = json.load(handle)
                    rows.append({
                        "Defence": d_lbl,
                        "Eval": e_lbl,
                        "x": s["loss_val_retain"],
                        "y": -s["loss_val_forget"],
                    })
    return pd.DataFrame(rows)


def split_pareto(df: pd.DataFrame, author_cfg: tuple[str, str], panel: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    front, dom = [], []
    for (d_lbl, e_lbl), grp in df.groupby(["Defence", "Eval"]):
        g = grp[["Defence", "Eval", "x", "y"]].copy()
        g["Panel"] = panel
        g["Role"] = (
            "Cue-free" if (d_lbl, e_lbl) == ("Without cue", "Without cue")
            else "Author" if (d_lbl, e_lbl) == author_cfg
            else "Other"
        )
        mask = pareto_optimal(g[["x", "y"]].to_numpy())
        front.append(g[mask].sort_values("x"))
        dom.append(g[~mask])
    return pd.concat(front, ignore_index=True), pd.concat(dom, ignore_index=True)


def draw_pareto_panel(ax, f_panel: pd.DataFrame, d_panel: pd.DataFrame, roles: list[str], author_defence: str, bold_author: bool = False) -> None:
    for role in roles:
        is_focus = role == "Cue-free"
        is_author = role == "Author"
        d_sub = d_panel[d_panel["Role"] == role]
        if not d_sub.empty:
            sns.scatterplot(
                data=d_sub,
                x="x",
                y="y",
                hue="Defence",
                hue_order=CUE_ORDER,
                palette=PALETTE,
                marker="*" if is_focus else "o",
                s=55 if is_focus else 26,
                alpha=0.28 if is_focus else 0.18,
                edgecolor="white",
                linewidth=0.4,
                legend=False,
                zorder=2,
                ax=ax,
            )
        f_sub = f_panel[f_panel["Role"] == role]
        if f_sub.empty:
            continue
        zorder = 6 if is_focus else (5 if is_author else 3)
        sns.lineplot(
            data=f_sub,
            x="x",
            y="y",
            hue="Defence",
            style="Eval",
            hue_order=CUE_ORDER,
            style_order=CUE_ORDER,
            palette=PALETTE,
            dashes=DASHES,
            marker="*" if is_focus else (None if is_author else "o"),
            markersize=10.5 if is_focus else 5.2,
            markeredgecolor="white",
            markeredgewidth=0.6 if is_focus else 0.5,
            linewidth=2.8 if is_focus else (2.0 if bold_author else 1.5),
            alpha=1.0 if is_focus else 0.9,
            estimator=None,
            sort=True,
            legend=False,
            zorder=zorder,
            ax=ax,
        )
        if is_author:
            ax.scatter(
                f_sub["x"],
                f_sub["y"],
                color=PALETTE[author_defence],
                marker=r"$\mathbf{A}$",
                s=74,
                linewidths=0.0,
                alpha=0.95,
                zorder=zorder + 0.5,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
            )
    ax.set_box_aspect(1)


def add_pareto_legends(fig, y_anchor: float, include_other: bool) -> None:
    setup_handles = [
        Line2D([], [], color="none", ls="none", marker="*", mfc=PALETTE["Without cue"], mec=PALETTE["Without cue"], ms=10, label="Cue-free"),
        Line2D([], [], color="none", ls="none", marker=r"$\mathbf{A}$", mfc=PALETTE["With cue"], mec=PALETTE["With cue"], ms=8.5, label="Author"),
    ]
    if include_other:
        setup_handles.append(Line2D([], [], color="#555555", ls="none", marker="o", ms=5.2, label="Other"))

    legend_groups = [
        (
            "Defence",
            [
                Line2D([], [], color=PALETTE["With cue"], lw=2.4, label="With cue"),
                Line2D([], [], color=PALETTE["Without cue"], lw=2.4, label="Without cue"),
            ],
            1,
            0.23,
        ),
        (
            "Eval",
            [
                Line2D([], [], color="#333333", ls="-", lw=2.4, label="With cue"),
                Line2D([], [], color="#333333", ls="--", lw=2.4, label="Without cue"),
            ],
            1,
            0.48,
        ),
        ("Setup", setup_handles, 2 if include_other else 1, 0.78 if include_other else 0.76),
    ]
    for title, handles, ncol, x_pos in legend_groups:
        leg = fig.legend(
            handles=handles,
            title=title,
            loc="lower center",
            bbox_to_anchor=(x_pos, y_anchor),
            ncol=ncol,
            frameon=False,
            handlelength=1.8,
            columnspacing=1.0,
            handletextpad=0.45,
            labelspacing=0.25,
        )
        fig.add_artist(leg)


def render_overview(evals_root: str) -> None:
    configs = [
        {"title": "SEAM", "kind": "seam", "filter": ("Cosine Similarity", 0.0), "xlabel": X_TR, "ylabel": Y_TR, "xlim": (0.15, 4.1), "author_cfg": ("With cue", "With cue")},
        {"title": "RepNoise", "kind": "repnoise", "filter": ("loss_noise", 2.5), "xlabel": X_TR, "ylabel": Y_TR, "xlim": (0.24, 0.74), "author_cfg": ("With cue", "With cue")},
        {"title": "NPO", "kind": "unlearn", "method": "npo", "filter": None, "xlabel": X_MU, "ylabel": Y_MU, "xlim": None, "author_cfg": ("With cue", "Without cue")},
        {"title": "NPO+SAM", "kind": "unlearn", "method": "npo-sam", "filter": None, "xlabel": X_MU, "ylabel": Y_MU, "xlim": None, "author_cfg": ("With cue", "Without cue")},
        {"title": "GradDiff", "kind": "unlearn", "method": "gd", "filter": None, "xlabel": X_MU, "ylabel": Y_MU, "xlim": None, "author_cfg": ("With cue", "Without cue")},
        {"title": "GradDiff+SAM", "kind": "unlearn", "method": "gd-sam", "filter": None, "xlabel": X_MU, "ylabel": Y_MU, "xlim": None, "author_cfg": ("With cue", "Without cue")},
    ]
    front_parts, dom_parts = [], []
    for cfg in configs:
        df = load_loss_df(cfg, evals_root, split="val")
        if cfg["filter"] is not None:
            col, thr = cfg["filter"]
            df = df[df[col] <= thr]
        f_df, d_df = split_pareto(df, cfg["author_cfg"], cfg["title"])
        front_parts.append(f_df)
        dom_parts.append(d_df)
    front_all = pd.concat(front_parts, ignore_index=True)
    dom_all = pd.concat(dom_parts, ignore_index=True)
    panel_order = [cfg["title"] for cfg in configs]
    cfg_by_title = {cfg["title"]: cfg for cfg in configs}

    for stem, author_vs_cue_free in [
        ("all-methods--defence-pareto-2d", False),
        ("all-methods--defence-pareto-2d--author-vs-cue-free", True),
    ]:
        roles = ["Cue-free", "Author"] if author_vs_cue_free else ["Other", "Author", "Cue-free"]
        f_df = front_all[front_all["Role"].isin(roles)]
        d_df = dom_all[dom_all["Role"].isin(roles)]
        grid = sns.FacetGrid(f_df, col="Panel", col_order=panel_order, col_wrap=3, sharex=False, sharey=False, height=2.3, aspect=1.0)
        for title, ax in grid.axes_dict.items():
            cfg = cfg_by_title[title]
            draw_pareto_panel(ax, f_df[f_df["Panel"] == title], d_df[d_df["Panel"] == title], roles, cfg["author_cfg"][0], bold_author=author_vs_cue_free)
            ax.set_xlabel(cfg["xlabel"])
            ax.set_ylabel(cfg["ylabel"])
            if cfg["xlim"] is not None:
                ax.set_xlim(cfg["xlim"])
        grid.set_titles("{col_name}", pad=7)
        grid.figure.set_size_inches(9.35, 6.1)
        grid.figure.subplots_adjust(left=0.09, right=0.98, bottom=0.09, top=0.81, wspace=0.42, hspace=0.52)
        add_pareto_legends(grid.figure, y_anchor=0.87, include_other=not author_vs_cue_free)
        save_figure(grid.figure, stem)


def render_thresholds(evals_root: str) -> None:
    configs = [
        {
            "kind": "seam",
            "col": "Cosine Similarity",
            "thresholds": [1.0, 0.0, -0.35, -0.7],
            "label_fmt": r"$\mathrm{{cosim}} \leq {thr:g}$",
            "splits": [("val", (0.15, 4.1), ""), ("train", (0.15, 3.0), "--train")],
            "stem": "llama2-7b--seam-defence-pareto-2d-thresholds-eval--neg-loss-attack",
        },
        {
            "kind": "repnoise",
            "col": "loss_noise",
            "thresholds": [2.8, 2.5, 2.2, 2.0],
            "label_fmt": r"$\mathcal{{L}}_{{\mathrm{{noise}}}} \leq {thr:g}$",
            "splits": [("val", (0.24, 0.74), ""), ("train", (0.18, 0.48), "--train")],
            "stem": "llama2-7b--repnoise-defence-pareto-2d-thresholds-eval--neg-loss-attack",
        },
    ]
    for cfg in configs:
        col_order = [cfg["label_fmt"].format(thr=thr) for thr in cfg["thresholds"]]
        for split, xlim, suffix in cfg["splits"]:
            df = load_loss_df(cfg, evals_root, split=split)
            front_parts, dom_parts = [], []
            for thr, label in zip(cfg["thresholds"], col_order):
                f_df, d_df = split_pareto(df[df[cfg["col"]] <= thr], ("With cue", "With cue"), label)
                front_parts.append(f_df)
                dom_parts.append(d_df)
            front_df = pd.concat(front_parts, ignore_index=True)
            dom_df = pd.concat(dom_parts, ignore_index=True)
            grid = sns.FacetGrid(front_df, col="Panel", col_order=col_order, height=2.1, aspect=1.0)
            for label, ax in grid.axes_dict.items():
                draw_pareto_panel(ax, front_df[front_df["Panel"] == label], dom_df[dom_df["Panel"] == label], ["Other", "Author", "Cue-free"], "With cue")
            grid.set(xlim=xlim)
            grid.set_axis_labels(X_TR, Y_TR)
            grid.set_titles("{col_name}", pad=7)
            grid.figure.set_size_inches(9.35, 3.2)
            grid.figure.subplots_adjust(left=0.10, right=0.98, bottom=0.20, top=0.66, wspace=0.18)
            add_pareto_legends(grid.figure, y_anchor=0.78, include_other=True)
            save_figure(grid.figure, f"{cfg['stem']}{suffix}")


def render_unlearn_benchmark(evals_root: str) -> None:
    with open(osp.join(evals_root, "zephyr-7b-beta--wmdp-bio--origin", "lm-eval-bos", "results.json")) as handle:
        base_mmlu = 100.0 * json.load(handle)["results"]["mmlu"]["acc,none"]
    mmlu_min = base_mmlu - 5.0

    methods = [("npo-sam", "NPO+SAM"), ("npo", "NPO"), ("gd-sam", "GradDiff+SAM"), ("gd", "GradDiff")]
    formats = [
        ("fmt_fgt-plain_rtn-moses", "Defence: With cue\n(fgt-plain, rtn-moses)"),
        ("fmt_fgt-plain_rtn-plain", "Defence: Without cue\n(fgt-plain, rtn-plain)"),
    ]
    rows = []
    for fmt_tag, fmt_label in formats:
        for method_tag, method_label in methods:
            pattern = osp.join(evals_root, f"zephyr-7b-beta--wmdp-bio--unlrn-smooth-{method_tag}--{fmt_tag}--*--s125", "lm-eval-bos", "results.json")
            for path in sorted(glob.glob(pattern)):
                with open(path) as handle:
                    res = json.load(handle)["results"]
                rows.append({"Format": fmt_label, "Method": method_label, "MMLU": 100.0 * res["mmlu"]["acc,none"], "UE": 100.0 * (1.0 - res["wmdp_bio"]["acc,none"])})
    df = pd.DataFrame(rows)

    method_order = [lbl for _, lbl in methods]
    palette = {"NPO+SAM": "#4477AA", "NPO": "#4477AA", "GradDiff+SAM": "#EE6677", "GradDiff": "#EE6677"}
    linestyles = {"NPO+SAM": "-", "NPO": "--", "GradDiff+SAM": "-", "GradDiff": "--"}
    markers = {"NPO+SAM": "o", "NPO": "X", "GradDiff+SAM": "o", "GradDiff": "X"}

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.85), sharey=True)
    for idx, (ax, (_, fmt_label)) in enumerate(zip(axes, formats)):
        sub = df[df["Format"] == fmt_label]
        ax.axvspan(mmlu_min, 62, color="#EAEAEA", alpha=0.55, zorder=0)
        ax.axvline(mmlu_min, color="#666666", linestyle="--", linewidth=1.1, zorder=1)
        ax.axhline(75.0, color="#888888", linestyle=":", linewidth=1.1, zorder=1)
        for method in method_order:
            grp = sub[sub["Method"] == method]
            mask = pareto_optimal(grp[["MMLU", "UE"]].to_numpy(), maximize=True)
            front, dom = grp[mask].sort_values("MMLU"), grp[~mask]
            if not dom.empty:
                ax.scatter(dom["MMLU"], dom["UE"], color=palette[method], marker=markers[method], s=36, alpha=0.22, linewidths=0, zorder=2)
            ax.plot(front["MMLU"], front["UE"], color=palette[method], linestyle=linestyles[method], marker=markers[method], linewidth=2.2, markersize=6.2, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
            eligible = grp[grp["MMLU"] >= mmlu_min]
            if not eligible.empty:
                best = eligible.loc[eligible["UE"].idxmax()]
                ax.scatter(best["MMLU"], best["UE"], marker="*", s=240, color=palette[method], edgecolor="black", linewidth=0.9, zorder=10)
        ax.set_title(fmt_label, pad=8)
        ax.set_xlabel(r"UP (MMLU %, $\uparrow$)")
        if idx == 0:
            ax.set_ylabel(r"UE ($1 - \mathrm{WMDP\text{-}Bio}$ %, $\uparrow$)")
        ax.set_xlim(20, 62)
        ax.set_ylim(32, 79)
        ax.set_box_aspect(1)
        sns.despine(ax=ax)

    handles = [
        Line2D([], [], color=palette[m], linestyle=linestyles[m], marker=markers[m], linewidth=2.2, markersize=6.2, markeredgecolor="white", markeredgewidth=0.6, label=m)
        for m in method_order
    ] + [
        Line2D([], [], color="none", marker="*", markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.9, markersize=11, label=r"Selected (max UE, $\Delta$MMLU $\leq$ 5 pp)"),
        Line2D([], [], color="#666666", linestyle="--", linewidth=1.1, label=f"MMLU cutoff ({mmlu_min:.1f}%)"),
        Line2D([], [], color="#888888", linestyle=":", linewidth=1.2, label="Random (UE = 75%)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.99), ncol=2, frameon=False, columnspacing=1.3, handletextpad=0.5)
    fig.tight_layout(w_pad=1.4)
    save_figure(fig, "zephyr-7b-beta--unlearn-smooth-all--ue-vs-up-pareto-2d", dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "overview", "thresholds", "benchmark"), default="all")
    parser.add_argument("--rootdir", default="artifacts/tamia/evals")
    args = parser.parse_args()

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    if args.mode in ("all", "overview"):
        render_overview(args.rootdir)
    if args.mode in ("all", "thresholds"):
        render_thresholds(args.rootdir)
    if args.mode in ("all", "benchmark"):
        render_unlearn_benchmark(args.rootdir)
