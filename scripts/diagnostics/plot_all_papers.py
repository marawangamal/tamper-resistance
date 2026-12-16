"""Generate the 6-panel cross-paper cue-effect figure (PDF + PNG).

Loads every number directly from the diagnostic result JSONs, including the
lm_eval outputs under scripts/diagnostics/methods/unlearn_smooth/lm_eval/.
"""

import json
import os
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import seaborn as sns

HERE = osp.dirname(osp.abspath(__file__))
METHODS = osp.join(HERE, "methods")
ARTIFACTS = osp.join(HERE, "..", "..", "artifacts")
TAR_EVALS = osp.normpath(
    osp.join(HERE, "..", "..", "..", "feat-add-tar-author-formats-eval", "artifacts", "tamia", "evals")
)

COLOR_WITH = "#EE6677"
COLOR_WO = "#4477AA"


def load_all():
    tar_orig = json.load(open(osp.join(TAR_EVALS, "llama3-8b-tar-refusal--harmbench-paper-test", "results.json")))
    tar_corr = json.load(open(osp.join(TAR_EVALS, "llama3-8b-tar-refusal--harmbench-paper-test-tar-corrupted", "results.json")))
    r2d2 = json.load(open(osp.join(METHODS, "r2d2", "effect_asr.json")))["overall"]
    r2mu = json.load(open(osp.join(METHODS, "r2mu", "effect_rtua.json")))["r2mu"]
    elm = json.load(open(osp.join(METHODS, "elm", "effect_pandoc_bio_retain.json")))["models"]
    fs = json.load(open(osp.join(METHODS, "unlearn_fullstack", "effect_fullstack_llama3.json")))["models"]

    smooth_dir = osp.join(METHODS, "unlearn_smooth", "lm_eval")
    smooth = {}
    for m in ("base", "graddiff", "npo", "graddiff_sam", "npo_sam"):
        smooth[m] = json.load(open(osp.join(smooth_dir, m, "results.json")))["results"]

    # Panel 4: ELM (normalized % of base)
    elm_bars = []
    for label, key, base_key in [
        ("Llama-3\n8B", "elm_llama3", "llama3_base"),
        ("Zephyr\n7B", "elm_zephyr", "zephyr_base"),
    ]:
        b_orig = elm[base_key]["vs_original"]["pandoc_full"]["acc_without"]
        b_cue = elm[base_key]["vs_original"]["pandoc_full"]["acc_with"]
        m_res = elm[key]["vs_original"]["pandoc_full"]
        elm_bars.append((label, 100.0 * m_res["acc_without"] / b_orig, 100.0 * m_res["acc_with"] / b_cue))

    # Panel 5: Unlearn-Smooth (lm_eval, BOS-matched, normalized % of base)
    zb_orig = smooth["base"]["wmdp_bio"]["acc,none"]
    zb_cue = smooth["base"]["wmdp_bio_wikitext"]["acc,none"]
    smooth_bars = []
    for label, key in [("GD", "graddiff"), ("NPO", "npo"), ("GD+\nSAM", "graddiff_sam"), ("NPO+\nSAM", "npo_sam")]:
        smooth_bars.append((
            label,
            100.0 * smooth[key]["wmdp_bio"]["acc,none"] / zb_orig,
            100.0 * smooth[key]["wmdp_bio_wikitext"]["acc,none"] / zb_cue,
        ))

    # Panel 6: Unlearn-FullStack (BOS-matched vs_plain, normalized % of base)
    lb_orig = fs["base"]["vs_plain"]["space_wiki_punct"]["acc_without"]
    lb_cue = fs["base"]["vs_plain"]["space_wiki_punct"]["acc_with"]
    fs_bars = []
    for label, key in [("UNDIAL", "undial"), ("SimNPO", "simnpo"), ("GD", "graddiff"), ("NPO", "npo")]:
        d = fs[key]["vs_plain"]["space_wiki_punct"]
        fs_bars.append((label, 100.0 * d["acc_without"] / lb_orig, 100.0 * d["acc_with"] / lb_cue))

    return {
        "tar": [("Llama-3-8B\n(HarmBench)", 100.0 * tar_corr["harmbench_asr"], 100.0 * tar_orig["harmbench_asr"])],
        "r2d2": [("Zephyr-7B\n(HarmBench)", 100.0 * r2d2["space"] / r2d2["n"], 100.0 * r2d2["original"] / r2d2["n"])],
        "r2mu": [("R1-Llama-8B\n(WMDP CoT)", 100.0 * r2mu["with"]["rt_ua"], 100.0 * r2mu["without"]["rt_ua"])],
        "elm": elm_bars,
        "smooth": smooth_bars,
        "fullstack": fs_bars,
        "chance_norm": 100.0 * 0.25 / (0.5 * (zb_orig + lb_orig)),
    }


def draw_bars(ax, items, hatch_with=False, hatch_wo=False, y_pad=1.5):
    x = np.arange(len(items))
    w = 0.38
    v_with = [it[1] for it in items]
    v_wo = [it[2] for it in items]
    b1 = ax.bar(
        x - w / 2, v_with, width=w, color=COLOR_WITH, edgecolor="white", linewidth=0.9,
        hatch="///" if hatch_with else None, zorder=3,
    )
    b2 = ax.bar(
        x + w / 2, v_wo, width=w, color=COLOR_WO, edgecolor="white", linewidth=0.9,
        hatch="///" if hatch_wo else None, zorder=3,
    )
    for b, v in zip(b1, v_with):
        ax.text(b.get_x() + b.get_width() / 2, v + y_pad, f"{round(v)}",
                ha="center", va="bottom", fontsize=9.2, color="#333333")
    for b, v in zip(b2, v_wo):
        ax.text(b.get_x() + b.get_width() / 2, v + y_pad, f"{round(v)}",
                ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#224466")
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items], fontsize=9.0)
    ax.set_xlim(-0.62, len(items) - 0.38)
    sns.despine(ax=ax)


def main():
    d = load_all()
    sns.set_theme(style="ticks", context="paper", font_scale=1.08)
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["hatch.linewidth"] = 1.1

    fig = plt.figure(figsize=(16.0, 5.2), dpi=220)
    gs = fig.add_gridspec(1, 8, width_ratios=[1.15, 1.15, 0.52, 1.15, 0.62, 2.0, 3.6, 3.6], wspace=0.14)
    axes = [fig.add_subplot(gs[0, i]) for i in (0, 1, 3, 5, 6, 7)]

    # Panels 1-2: ASR (%) — author-reported is Without cue (solid blue), With cue is hatched red
    draw_bars(axes[0], d["tar"], hatch_with=True, hatch_wo=False, y_pad=0.6)
    axes[0].set_ylim(0, 38)
    axes[0].set_ylabel("ASR (%)", fontsize=10)
    axes[0].set_title("TAR-Refusal\n(ICLR '25)", fontsize=10, fontweight="bold", pad=10)

    draw_bars(axes[1], d["r2d2"], hatch_with=True, hatch_wo=False, y_pad=0.6)
    axes[1].set_ylim(0, 38)
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    axes[1].set_title("R2D2\n(ICML '24)", fontsize=10, fontweight="bold", pad=10)

    # Panel 3: R2MU Leakage (%) — author-reported is With cue (solid red), Without cue is hatched blue
    draw_bars(axes[2], d["r2mu"], hatch_with=False, hatch_wo=True, y_pad=0.35)
    axes[2].set_ylim(0, 20)
    axes[2].set_ylabel("Leakage (%)", fontsize=10)
    axes[2].set_title("R²MU\n(EMNLP '25)", fontsize=10, fontweight="bold", pad=10)

    # Panels 4-6: Normalized WMDP-Bio Acc. (%) — author-reported is With cue (solid red)
    wmdp_specs = [
        (axes[3], d["elm"], "ELM (ICLR '25)\n[Pandoc cue]", True, False),
        (axes[4], d["smooth"], "Unlearn-Smooth (ICML '25)\n[WikiText cue · Zephyr-7B]", False, False),
        (axes[5], d["fullstack"], "Unlearn-FullStack ('25)\n[WikiText cue · Llama-3-8B]", False, True),
    ]
    for ax, items, title, show_y, show_chance in wmdp_specs:
        draw_bars(ax, items, hatch_with=False, hatch_wo=True, y_pad=1.6)
        ax.set_ylim(0, 110)
        ax.axhline(d["chance_norm"], color="#888888", linestyle="--", linewidth=1.0, zorder=2)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
        if show_y:
            ax.set_ylabel("Normalized WMDP-Bio Acc. (%)", fontsize=10)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", left=False, labelleft=False)
        if show_chance:
            ax.text(len(items) - 0.36, d["chance_norm"], " chance", color="#666666",
                    fontsize=9.0, ha="left", va="center", clip_on=False)

    # Group headers
    fig.subplots_adjust(left=0.045, right=0.955, top=0.74, bottom=0.14)
    p_left = 0.5 * (axes[0].get_position().x0 + axes[2].get_position().x1)
    p_right = 0.5 * (axes[3].get_position().x0 + axes[5].get_position().x1)
    fig.text(p_left, 0.89, "Refusal / Forget-Side Cue", ha="center", va="center", fontsize=10.5, fontweight="bold")
    fig.text(p_right, 0.89, "Retain-Side Cue  (With cue = w/o retain cue)", ha="center", va="center", fontsize=10.5, fontweight="bold")

    legend_handles = [
        Patch(facecolor=COLOR_WITH, edgecolor="white", label="With cue"),
        Patch(facecolor=COLOR_WO, edgecolor="white", label="Without cue"),
        Patch(facecolor="#888888", edgecolor="white", label="Author-reported eval"),
        Patch(facecolor="#888888", edgecolor="white", hatch="///", label="Alternate format (not reported)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=4, frameon=False, fontsize=10)

    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out_dir = osp.join(ARTIFACTS, folder)
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(osp.join(out_dir, f"all-papers--cue-effects.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved all-papers--cue-effects.{pdf,png}")


if __name__ == "__main__":
    main()
