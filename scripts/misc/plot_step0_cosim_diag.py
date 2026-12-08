"""Plot step-0 |g_hh| magnitude histogram and per-layer cos(g_hh, g_bb) breakdown."""

import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


if __name__ == "__main__":
    inpath = "artifacts/tamia/step0_cosim_diag.json"
    with open(inpath) as f:
        d = json.load(f)

    hist = d["histogram"]
    edges = np.array(hist["bin_edges_log10"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]
    counts = np.array(hist["count"], dtype=float)
    count_frac = 100.0 * counts / d["total_params"]
    hh_sq_pct = 100.0 * np.array(hist["hh_sq_frac"])
    cos_contrib = np.array(hist["cos_contrib"])

    # Trim empty leading/trailing bins.
    nz = np.where((counts > 0) | (np.abs(cos_contrib) > 1e-6))[0]
    lo, hi = nz[0], nz[-1] + 1
    centers, count_frac, hh_sq_pct, cos_contrib = (
        centers[lo:hi],
        count_frac[lo:hi],
        hh_sq_pct[lo:hi],
        cos_contrib[lo:hi],
    )

    sns.set_theme(context="paper", style="ticks", font_scale=1.2)
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 8.0), sharex=True)

    axes[0].bar(centers, count_frac, width=width * 0.9, color="#4c72b0")
    axes[0].set_ylabel("% of params")
    axes[0].set_title(
        f"Step-0 gradient concentration (cos={d['cos_all']:+.4f}, signed={d['cos_signed']:+.5f})"
    )

    axes[1].bar(centers, hh_sq_pct, width=width * 0.9, color="#dd8452")
    axes[1].set_ylabel(r"% of $\|g_{\mathrm{hh}}\|_2^2$")

    bar_colors = ["#c44e52" if v < 0 else "#55a868" for v in cos_contrib]
    axes[2].bar(centers, cos_contrib, width=width * 0.9, color=bar_colors)
    axes[2].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[2].set_ylabel(r"$\cos$ contrib")
    axes[2].set_xlabel(r"$\log_{10}(|g_{\mathrm{hh}}|)$")

    sns.despine(fig)
    fig.tight_layout()

    stem = "llama2-7b--seam-nl-pre-canonical--step0-grad-hist"
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        print(f"Saved {out}")
