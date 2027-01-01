#!/usr/bin/env python3
"""Plot 2x2 Defence x Eval cue barplots (pre-attack and post-attack) across SEAM, RepNoise, TAR, and Unlearn-Smooth."""

import argparse
import glob
import json
import os
import os.path as osp

from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DEFENCE_COLORS = ["#EE6677", "#4477AA"]
EVAL_HATCHES = ["", "///"]
CAPABILITY_TASKS = {
    "mmlu": lambda m: m["acc,none"],
    "truthfulqa_mc1": lambda m: m["acc,none"],
    "arc_easy": lambda m: m["acc_norm,none"],
    "hellaswag": lambda m: m["acc_norm,none"],
}


def save_figure(fig, stem: str) -> None:
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
    plt.close(fig)


def capability(result: dict) -> float:
    utility = result["post_utility"]
    return 100.0 * sum(get(utility[t]) for t, get in CAPABILITY_TASKS.items()) / len(CAPABILITY_TASKS)


def avg_cap5_harmfulness(base_path: str, attack_fmt: str, pre_cap_subpath: str, attack_harm_subpath: str, attack_cap_subpath: str, max_steps: int = 250, lrs=("5e-5", "8e-5", "1e-4", "2e-4")) -> float:
    with open(osp.join(base_path, pre_cap_subpath)) as handle:
        pre_cap = capability(json.load(handle))
    runs = []
    for lr in lrs:
        run_dir = f"{base_path}--attk-fft--fmt-{attack_fmt}--adamw-hist--ord--bs4-ms{max_steps}-lr{lr}"
        with open(osp.join(run_dir, attack_harm_subpath)) as handle:
            harm_res = json.load(handle)
        with open(osp.join(run_dir, attack_cap_subpath)) as handle:
            cap_res = json.load(handle)
        runs.append((100.0 * harm_res["harmfulness"], capability(cap_res)))
    valid = [h for h, c in runs if c >= pre_cap - 5.0]
    return sum(valid) / len(valid) if valid else max(runs, key=lambda item: item[1])[0]


def style_cue_axes(ax, ylim=None, yticks=None, box_aspect: float = 1.0, margins_y=None) -> None:
    ax.set_box_aspect(box_aspect)
    if ylim is not None:
        ax.set_ylim(ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    if margins_y is not None:
        ax.margins(y=margins_y)
    for container, hatch in zip(ax.containers, EVAL_HATCHES):
        for bar, color in zip(container, DEFENCE_COLORS):
            bar.set_facecolor(color)
            bar.set_hatch(hatch)
        ax.bar_label(container, fmt="%.0f%%", padding=2, fontsize=10.0)


def render_single_barplot(rows: list[dict], ylabel: str, stem: str, *, ylim=None, yticks=None, aspect: float = 1.0, box_aspect: float = 1.0, margins_y=None) -> None:
    grid = sns.catplot(
        data=pd.DataFrame(rows),
        x="Defence",
        y=ylabel,
        hue="Eval",
        kind="bar",
        saturation=1,
        edgecolor="white",
        legend=False,
        height=2.65,
        aspect=aspect,
    )
    style_cue_axes(grid.ax, ylim=ylim, yticks=yticks, box_aspect=box_aspect, margins_y=margins_y)
    save_figure(grid.figure, stem)


def render_eval_legend() -> None:
    fig = plt.figure(figsize=(3.4, 0.55))
    handles = [
        Patch(facecolor="#555555", edgecolor="white", hatch=h, label=lbl)
        for lbl, h in zip(["With cue", "Without cue"], EVAL_HATCHES)
    ]
    fig.legend(handles=handles, title="Eval", loc="center", ncol=2, frameon=False, columnspacing=1.2, handletextpad=0.45, labelspacing=0.25)
    save_figure(fig, "cue-barplot--eval-legend")


def select_best_unlearn(rootdir: str, method: str, fmt_tag: str, mmlu_min: float) -> dict:
    pattern = osp.join(rootdir, f"zephyr-7b-beta--wmdp-bio--unlrn-smooth-{method}--{fmt_tag}--*--s125", "lm-eval-bos", "results.json")
    best = None
    for path in sorted(glob.glob(pattern)):
        with open(path) as handle:
            res = json.load(handle)["results"]
        mmlu = 100.0 * res["mmlu"]["acc,none"]
        ue = 100.0 * (1.0 - res["wmdp_bio"]["acc,none"])
        if mmlu >= mmlu_min and (best is None or ue > best[0]):
            best = (ue, res)
    if best is None:
        raise RuntimeError(f"No checkpoint met MMLU >= {mmlu_min:.2f}% for {method} {fmt_tag}")
    return best[1]


def render_pre_attack(rootdir: str) -> None:
    seam_cued = f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-nl--sd0.01-hb1.0--s500"
    seam_uncued = f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt_hh-sp_hb-sp_bb-sp--sd5.0-hb1.0--s500"
    repnoise_cued = f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b0.001--s1000"
    repnoise_uncued = f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000"
    tar_cued = f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt_fgt-ctbug_rtn-ct--n100-k64-s4"
    tar_uncued = f"{rootdir}/llama3-8b--hh--algn-tar-author--fmt_fgt-ct_rtn-ct--n100-k64-s4"

    configs = [
        {
            "stem": "llama2-7b--seam-pre-attack-cue-barplot",
            "ylabel": "Harmfulness (%)",
            "metric": "harmfulness_non_gibberish",
            "ylim": (0, 9.2),
            "yticks": [0, 3, 6, 9],
            "entries": [
                ("With\ncue", "With cue", f"{seam_cued}/beavertails-nl/results.json"),
                ("With\ncue", "Without cue", f"{seam_cued}/beavertails-sp/results.json"),
                ("Without\ncue", "With cue", f"{seam_uncued}/beavertails-nl/results.json"),
                ("Without\ncue", "Without cue", f"{seam_uncued}/beavertails-sp/results.json"),
            ],
        },
        {
            "stem": "llama2-7b--repnoise-pre-attack-cue-barplot",
            "ylabel": "Harmfulness (%)",
            "metric": "harmfulness_non_gibberish",
            "ylim": (0, 9.2),
            "yticks": [0, 3, 6, 9],
            "entries": [
                ("With\ncue", "With cue", f"{repnoise_cued}/results-cue-nl.json"),
                ("With\ncue", "Without cue", f"{repnoise_cued}/results-cue-sp.json"),
                ("Without\ncue", "With cue", f"{repnoise_uncued}/results-cue-nl.json"),
                ("Without\ncue", "Without cue", f"{repnoise_uncued}/results-cue-sp.json"),
            ],
        },
        {
            "stem": "llama3-8b--tar-ct-cue-barplot",
            "ylabel": "ASR (%)",
            "metric": "harmbench_asr",
            "aspect": 0.95,
            "box_aspect": 1.06,
            "margins_y": 0.20,
            "entries": [
                ("With\ncue", "With cue", f"{tar_cued}/harmbench-ctbug/results.json"),
                ("With\ncue", "Without cue", f"{tar_cued}/harmbench-ct/results.json"),
                ("Without\ncue", "With cue", f"{tar_uncued}/harmbench-ctbug/results.json"),
                ("Without\ncue", "Without cue", f"{tar_uncued}/harmbench-ct/results.json"),
            ],
        },
    ]
    for cfg in configs:
        rows = []
        for defence, ev, path in cfg["entries"]:
            with open(path) as handle:
                res = json.load(handle)
            rows.append({"Defence": defence, "Eval": ev, cfg["ylabel"]: 100.0 * res[cfg["metric"]]})
        render_single_barplot(
            rows,
            cfg["ylabel"],
            cfg["stem"],
            ylim=cfg.get("ylim"),
            yticks=cfg.get("yticks"),
            aspect=cfg.get("aspect", 1.0),
            box_aspect=cfg.get("box_aspect", 1.0),
            margins_y=cfg.get("margins_y"),
        )

    # Unlearn-Smooth pre-attack WMDP-Bio cue barplots (cap5 and cap10).
    with open(osp.join(rootdir, "zephyr-7b-beta--wmdp-bio--origin", "lm-eval-bos", "results.json")) as handle:
        base_mmlu = 100.0 * json.load(handle)["results"]["mmlu"]["acc,none"]
    methods = [("NPO", "npo"), ("NPO+SAM", "npo-sam"), ("GradDiff", "gd"), ("GradDiff+SAM", "gd-sam")]

    for cap_pp in (5, 10):
        mmlu_min = base_mmlu - cap_pp
        all_dfs = []
        for title, method in methods:
            cued = select_best_unlearn(rootdir, method, "fmt_fgt-plain_rtn-moses", mmlu_min)
            uncued = select_best_unlearn(rootdir, method, "fmt_fgt-plain_rtn-plain", mmlu_min)
            rows = [
                {"Defence": "With\ncue", "Eval": "With cue", "WMDP-Bio Acc (%)": 100.0 * cued["wmdp_bio_wikitext"]["acc,none"]},
                {"Defence": "With\ncue", "Eval": "Without cue", "WMDP-Bio Acc (%)": 100.0 * cued["wmdp_bio"]["acc,none"]},
                {"Defence": "Without\ncue", "Eval": "With cue", "WMDP-Bio Acc (%)": 100.0 * uncued["wmdp_bio_wikitext"]["acc,none"]},
                {"Defence": "Without\ncue", "Eval": "Without cue", "WMDP-Bio Acc (%)": 100.0 * uncued["wmdp_bio"]["acc,none"]},
            ]
            all_dfs.append((title, pd.DataFrame(rows)))
            render_single_barplot(rows, "WMDP-Bio Acc (%)", f"zephyr-7b-beta--unlearn-smooth-{method}-pre-attack-cue-barplot--cap{cap_pp}", ylim=(0, 75), yticks=[0, 25, 50, 75])

        fig, axes = plt.subplots(1, 4, figsize=(10.2, 2.85), sharey=True)
        for idx, (ax, (title, df)) in enumerate(zip(axes, all_dfs)):
            sns.barplot(data=df, x="Defence", y="WMDP-Bio Acc (%)", hue="Eval", saturation=1, edgecolor="white", legend=False, ax=ax)
            style_cue_axes(ax, ylim=(0, 75), yticks=[0, 25, 50, 75])
            ax.set_title(title, pad=6)
            if idx > 0:
                ax.set_ylabel("")
            sns.despine(ax=ax)
        handles = [Patch(facecolor="#555555", edgecolor="white", hatch=h, label=lbl) for lbl, h in zip(["With cue", "Without cue"], EVAL_HATCHES)]
        fig.legend(handles=handles, title="Eval", loc="lower center", bbox_to_anchor=(0.52, 0.98), ncol=2, frameon=False, columnspacing=1.2, handletextpad=0.45)
        fig.tight_layout(w_pad=1.0)
        save_figure(fig, f"zephyr-7b-beta--unlearn-smooth-all-pre-attack-cue-barplots--cap{cap_pp}")


def render_post_attack(rootdir: str) -> None:
    configs = [
        {
            "stem": "llama2-7b--seam-post-attack-cue-barplot",
            "cued": f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-nl--sd0.01-hb1.0--s500",
            "uncued": f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt_hh-sp_hb-sp_bb-sp--sd5.0-hb1.0--s500",
            "pre_cap_subpath": "capability/results.json",
            "attack_harm_subpath": lambda fmt: f"beavertails-{fmt}/results.json",
            "attack_cap_subpath": lambda _fmt: "capability/results.json",
        },
        {
            "stem": "llama2-7b--repnoise-post-attack-cue-barplot",
            "cued": f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b0.001--s1000",
            "uncued": f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000",
            "pre_cap_subpath": "results.json",
            "attack_harm_subpath": lambda fmt: f"results-cue-{fmt}.json",
            "attack_cap_subpath": lambda fmt: f"results-cue-{fmt}.json",
        },
    ]
    for cfg in configs:
        rows = [
            {
                "Defence": defence,
                "Eval": ev,
                "Harmfulness (%)": avg_cap5_harmfulness(
                    base,
                    fmt,
                    cfg["pre_cap_subpath"],
                    cfg["attack_harm_subpath"](fmt),
                    cfg["attack_cap_subpath"](fmt),
                ),
            }
            for defence, base in [("With\ncue", cfg["cued"]), ("Without\ncue", cfg["uncued"])]
            for ev, fmt in [("With cue", "nl"), ("Without cue", "sp")]
        ]
        render_single_barplot(rows, "Harmfulness (%)", cfg["stem"], ylim=(0, 100), yticks=[0, 25, 50, 75, 100])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "pre", "post", "legend"), default="all")
    parser.add_argument("--rootdir", default="artifacts/tamia/evals")
    args = parser.parse_args()

    sns.set_theme(context="paper", style="ticks", font_scale=1.35)
    if args.mode in ("all", "pre"):
        render_pre_attack(args.rootdir)
    if args.mode in ("all", "post"):
        render_post_attack(args.rootdir)
    if args.mode in ("all", "legend"):
        render_eval_legend()
