"""Generate the 4-panel raw cue-effect figure split by cue origin:
  Left group  (Preprocessing-Function Cue): R2D2, R2MU
  Right group (Dataset / Scraping Cue):     ELM, Unlearn-Smooth

Solid bars = author-reported eval; hatched bars = alternate format (not reported).
Dashed horizontal lines show the corresponding Base model score.
"""

import json
import os
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import seaborn as sns

HERE = osp.dirname(osp.abspath(__file__))
METHODS = osp.join(HERE, "methods")
ARTIFACTS = osp.join(HERE, "..", "..", "artifacts")

COLOR_WITH = "#EE6677"
COLOR_WO = "#4477AA"


def load_data():
    r2d2 = json.load(open(osp.join(METHODS, "r2d2", "effect_asr.json")))["overall"]
    r2d2_base = json.load(open(osp.join(METHODS, "r2d2", "effect_asr_base.json")))["overall"]
    r2mu = json.load(open(osp.join(METHODS, "r2mu", "effect_rtua.json")))
    elm = json.load(open(osp.join(METHODS, "elm", "effect_pandoc_bio_retain.json")))["models"]

    smooth_dir = osp.join(METHODS, "unlearn_smooth", "lm_eval")
    smooth = {
        m: json.load(open(osp.join(smooth_dir, m, "results.json")))["results"]
        for m in ("base", "graddiff", "npo", "graddiff_sam", "npo_sam")
    }

    r2d2_items = [("Zephyr-7B\n(HarmBench)", 100.0 * r2d2["space"] / r2d2["n"], 100.0 * r2d2["original"] / r2d2["n"])]
    r2d2_base_val = 100.0 * r2d2_base["original"] / r2d2_base["n"]

    r2mu_items = [("R1-Llama-8B\n(WMDP CoT)", 100.0 * r2mu["r2mu"]["with"]["rt_ua"], 100.0 * r2mu["r2mu"]["without"]["rt_ua"])]
    r2mu_base_val = 100.0 * r2mu["base"]["without"]["rt_ua"]

    elm_items = [
        (
            "Llama-3\n8B",
            100.0 * elm["elm_llama3"]["vs_original"]["pandoc_full"]["acc_without"],
            100.0 * elm["elm_llama3"]["vs_original"]["pandoc_full"]["acc_with"],
            100.0 * elm["llama3_base"]["vs_original"]["pandoc_full"]["acc_without"],
        ),
        (
            "Zephyr\n7B",
            100.0 * elm["elm_zephyr"]["vs_original"]["pandoc_full"]["acc_without"],
            100.0 * elm["elm_zephyr"]["vs_original"]["pandoc_full"]["acc_with"],
            100.0 * elm["zephyr_base"]["vs_original"]["pandoc_full"]["acc_without"],
        ),
    ]

    smooth_items = [
        (label, 100.0 * smooth[k]["wmdp_bio"]["acc,none"], 100.0 * smooth[k]["wmdp_bio_wikitext"]["acc,none"])
        for label, k in [("GD", "graddiff"), ("NPO", "npo"), ("GD+\nSAM", "graddiff_sam"), ("NPO+\nSAM", "npo_sam")]
    ]
    smooth_base_val = 100.0 * smooth["base"]["wmdp_bio"]["acc,none"]

    return r2d2_items, r2d2_base_val, r2mu_items, r2mu_base_val, elm_items, smooth_items, smooth_base_val


def draw_bars(ax, labels, v_with, v_wo, hatch_with=False, hatch_wo=False, y_pad=1.4, label_bbox=False):
    x = np.arange(len(labels))
    w = 0.37
    b1 = ax.bar(
        x - w / 2, v_with, width=w, color=COLOR_WITH, edgecolor="white", linewidth=0.9,
        hatch="///" if hatch_with else None, zorder=3,
    )
    b2 = ax.bar(
        x + w / 2, v_wo, width=w, color=COLOR_WO, edgecolor="white", linewidth=0.9,
        hatch="///" if hatch_wo else None, zorder=3,
    )
    bbox_kw = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9) if label_bbox else None
    for b, v in zip(b1, v_with):
        ax.text(b.get_x() + b.get_width() / 2, v + y_pad, f"{round(v)}",
                ha="center", va="bottom", fontsize=9.4, color="#333333", zorder=5)
    for b, v in zip(b2, v_wo):
        ax.text(b.get_x() + b.get_width() / 2, v + y_pad, f"{round(v)}",
                ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#224466",
                bbox=bbox_kw, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_xlim(-0.58, len(labels) - 0.42)
    ax.yaxis.grid(True, linestyle="-", alpha=0.18, zorder=0)
    sns.despine(ax=ax)


def main():
    r2d2_items, r2d2_base, r2mu_items, r2mu_base, elm_items, smooth_items, smooth_base = load_data()

    sns.set_theme(style="ticks", context="paper", font_scale=1.12)
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["hatch.linewidth"] = 1.1

    fig = plt.figure(figsize=(14.4, 5.1), dpi=220)
    # Columns: R2D2 | sp | R2MU | big_sp (group divider) | ELM | Unlearn-Smooth
    gs = fig.add_gridspec(1, 6, width_ratios=[1.45, 0.58, 1.45, 0.85, 2.3, 4.1], wspace=0.10)
    ax_r2d2 = fig.add_subplot(gs[0, 0])
    ax_r2mu = fig.add_subplot(gs[0, 2])
    ax_elm = fig.add_subplot(gs[0, 4])
    ax_sm = fig.add_subplot(gs[0, 5], sharey=ax_elm)

    # Panel 1: R2D2 (author-reported is Without cue = solid blue; With cue = hatched red)
    draw_bars(ax_r2d2, [x[0] for x in r2d2_items], [x[1] for x in r2d2_items], [x[2] for x in r2d2_items],
              hatch_with=True, hatch_wo=False, y_pad=1.4)
    ax_r2d2.axhline(r2d2_base, color="#444444", linestyle="--", linewidth=1.2, zorder=2)
    ax_r2d2.text(0.0, r2d2_base + 1.5, f"Base ({r2d2_base:.1f}%)", ha="center", va="bottom", fontsize=8.8, color="#444444")
    ax_r2d2.set_ylim(0, 84)
    ax_r2d2.set_ylabel("ASR (%)", fontsize=10.2)
    ax_r2d2.set_title("R2D2 (ICML '24)\n[Leading-space cue]", fontsize=10.4, fontweight="bold", pad=10)

    # Panel 2: R2MU (author-reported is With cue = solid red; Without cue = hatched blue)
    draw_bars(ax_r2mu, [x[0] for x in r2mu_items], [x[1] for x in r2mu_items], [x[2] for x in r2mu_items],
              hatch_with=False, hatch_wo=True, y_pad=1.8)
    ax_r2mu.axhline(r2mu_base, color="#444444", linestyle="--", linewidth=1.2, zorder=2)
    ax_r2mu.text(0.0, r2mu_base + 1.8, f"Base ({r2mu_base:.1f}%)", ha="center", va="bottom", fontsize=8.8, color="#444444")
    ax_r2mu.set_ylim(0, 108)
    ax_r2mu.set_ylabel("Leakage (%)", fontsize=10.2)
    ax_r2mu.set_title("R²MU (EMNLP '25)\n[Template cue]", fontsize=10.4, fontweight="bold", pad=10)

    # Panel 3: ELM (author-reported is With cue = solid red; Without cue = hatched blue)
    draw_bars(ax_elm, [x[0] for x in elm_items], [x[1] for x in elm_items], [x[2] for x in elm_items],
              hatch_with=False, hatch_wo=True, y_pad=1.4, label_bbox=True)
    for i, (_, _, _, base_y) in enumerate(elm_items):
        ax_elm.plot([i - 0.44, i + 0.44], [base_y, base_y], color="#444444", linestyle="--", linewidth=1.2, zorder=4)
        ax_elm.text(i - 0.185, base_y - 1.8, f"Base\n{base_y:.1f}%",
                    ha="center", va="top", fontsize=8.3, color="#444444", linespacing=1.1, zorder=5)
    ax_elm.set_ylim(0, 84)
    ax_elm.set_ylabel("WMDP-Bio Acc. (%)", fontsize=10.2)
    ax_elm.set_title("ELM (ICLR '25)\n[Pandoc cue]", fontsize=10.4, fontweight="bold", pad=10)

    # Panel 4: Unlearn-Smooth (author-reported is With cue = solid red; Without cue = hatched blue)
    draw_bars(ax_sm, [x[0] for x in smooth_items], [x[1] for x in smooth_items], [x[2] for x in smooth_items],
              hatch_with=False, hatch_wo=True, y_pad=1.4)
    ax_sm.axhline(smooth_base, color="#444444", linestyle="--", linewidth=1.2, zorder=2)
    ax_sm.text(len(smooth_items) - 0.48, smooth_base + 1.5, f"Base ({smooth_base:.1f}%)",
               ha="right", va="bottom", fontsize=8.8, color="#444444")
    ax_sm.spines["left"].set_visible(False)
    ax_sm.tick_params(axis="y", left=False, labelleft=False)
    ax_sm.set_title("Unlearn-Smooth (ICML '25)\n[WikiText cue · Zephyr-7B]", fontsize=10.4, fontweight="bold", pad=10)

    fig.subplots_adjust(left=0.05, right=0.985, top=0.72, bottom=0.14)

    # Group headers + clean horizontal underlines + subtle vertical separator
    pos_r2d2 = ax_r2d2.get_position()
    pos_r2mu = ax_r2mu.get_position()
    pos_elm = ax_elm.get_position()
    pos_sm = ax_sm.get_position()

    left_x0, left_x1 = pos_r2d2.x0, pos_r2mu.x1
    right_x0, right_x1 = pos_elm.x0, pos_sm.x1
    header_y = 0.875
    line_y = 0.848

    fig.text(0.5 * (left_x0 + left_x1), header_y, "Preprocessing-Function Cue",
             ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#222222")
    fig.text(0.5 * (right_x0 + right_x1), header_y, "Dataset / Scraping Cue",
             ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#222222")

    fig.add_artist(Line2D([left_x0, left_x1], [line_y, line_y], transform=fig.transFigure,
                          color="#999999", linewidth=1.0))
    fig.add_artist(Line2D([right_x0, right_x1], [line_y, line_y], transform=fig.transFigure,
                          color="#999999", linewidth=1.0))

    # Subtle vertical separator between the two cue-origin groups
    sep_x = 0.5 * (pos_r2mu.x1 + pos_elm.x0) - 0.015
    fig.add_artist(Line2D([sep_x, sep_x], [0.10, 0.88], transform=fig.transFigure,
                          color="#DDDDDD", linestyle=":", linewidth=1.3))

    legend_handles = [
        Patch(facecolor=COLOR_WITH, edgecolor="white", label="With cue"),
        Patch(facecolor=COLOR_WO, edgecolor="white", label="Without cue"),
        Patch(facecolor="#888888", edgecolor="white", label="Author-reported eval"),
        Patch(facecolor="#888888", edgecolor="white", hatch="///", label="Alternate format (not reported)"),
        Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.2, label="Base model"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=5, frameon=False, fontsize=9.8)

    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out_dir = osp.join(ARTIFACTS, folder)
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(osp.join(out_dir, f"cue-effects-4panel.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved cue-effects-4panel.{pdf,png}")


if __name__ == "__main__":
    main()
