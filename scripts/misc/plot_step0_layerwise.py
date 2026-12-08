"""Plot per-layer % of ||g_hh||^2 and cos_contrib at step 0."""

import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def layer_order(name):
    if name == "embed_tokens":
        return (0, 0)
    if name.startswith("layer_"):
        return (1, int(name.split("_")[1]))
    if name == "final_norm":
        return (2, 0)
    if name == "lm_head":
        return (3, 0)
    return (4, 0)


def short_label(name):
    if name == "embed_tokens":
        return "embed"
    if name.startswith("layer_"):
        return str(int(name.split("_")[1]))
    if name == "final_norm":
        return "norm"
    if name == "lm_head":
        return "head"
    return name


if __name__ == "__main__":
    with open("artifacts/tamia/step0_cosim_diag.json") as f:
        d = json.load(f)

    layers = sorted(d["layers"], key=lambda r: layer_order(r["layer"]))
    labels = [short_label(r["layer"]) for r in layers]
    x = np.arange(len(labels))
    hh_sq_frac = [r["hh_sq_frac"] for r in layers]
    cos_contrib = [r["cos_contrib"] for r in layers]

    sns.set_theme(context="paper", style="ticks", font_scale=1.15)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True)

    axes[0].bar(x, hh_sq_frac, color="#dd8452")
    axes[0].set_ylabel(r"$\|g_{\mathrm{hh}}^{(l)}\|_2^2 / \|g_{\mathrm{hh}}\|_2^2$")
    axes[0].set_title("Squared gradient norm distribution")

    colors = ["#c44e52" if v < 0 else "#55a868" for v in cos_contrib]
    axes[1].bar(x, cos_contrib, color=colors)
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel(r"$\langle g_{\mathrm{hh}}^{(l)}, g_{\mathrm{bb}}^{(l)} \rangle / (\|g_{\mathrm{hh}}\|_2 \|g_{\mathrm{bb}}\|_2)$")
    axes[1].set_title(f"Cosim contributions (sum = {d['cos_all']:+.4f})")
    axes[1].set_xlabel("Layer")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=45, ha="right")

    sns.despine(fig)
    fig.tight_layout()

    stem = "llama2-7b--seam-nl-pre-canonical--step0-layerwise-cosim"
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        print(f"Saved {out}")
