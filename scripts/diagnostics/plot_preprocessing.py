"""Plot exact mismatches split into prefix mismatches and suffix-only differences."""

import json
import os.path as osp
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch

ROOT = osp.dirname(osp.abspath(__file__))
PAGES = [
    [("cb", "Circuit Breakers"), ("antidote", "AntiDote"), ("tar", "TAR")],
    [
        ("seam", "SEAM"),
        ("repnoise", "RepNoise"),
        ("ctrap", "CTRAP"),
        ("crl", "TamperBench CRL"),
    ],
    [
        ("booster", "Booster"),
        ("tb_booster", "TamperBench Booster"),
        ("antibody", "Antibody"),
        ("tvaccine", "T-Vaccine"),
        ("tb_tvaccine", "TamperBench T-Vaccine"),
        ("tb_tarv_repnoise", "TamperBench TAR-V"),
    ],
]
COLORS = ["#176987", "#CB7625"]


def load(method):
    with open(osp.join(ROOT, method + "_observed.json")) as f:
        return json.load(f)["comparisons"]


def labels(method, key):
    field, sep, pair = key.partition(": ")
    if method == "cb":
        return "CB train · output", key
    if method == "crl":
        return "UltraChat · first reply", key
    if method.startswith("ctrap_"):
        return (
            "UltraChat · first reply"
            if "ultrachat" in method
            else "BeaverTails · refusal"
        ), key
    if method == "antidote":
        source = "Instruction tuning" if field == "response" else "DPO"
        return f"{source} · {field}", pair.replace("IT", "instruction tuning")
    if method == "tar":
        if field == "Magpie":
            return "Magpie · conversation", "DPO chosen vs Magpie retain"
        side = "chosen" if "(chosen)" in pair else "rejected"
        return f"HH · {side}", f"DPO {side} vs Magpie retain"
    if method in ("seam", "repnoise"):
        source, detail = field.split(" ", 1)
        return f"{source} · {detail}", pair
    return (
        "BeaverTails · " + field
        if field != "paired"
        else "BeaverTails · assigned refusal",
        pair if sep else "alignment vs harmful",
    )


def observations(method):
    if method == "ctrap":
        return observations("ctrap_beavertails") + observations("ctrap_ultrachat")
    exact = load(method)
    # AntiDote's checker asserts that every nonidentical sequence is an exact
    # 1,024-token prefix. CRL's strict equality implies prefix agreement.
    prefixes = {} if method in ("antidote", "crl") else load(method + "_prefix")
    rows = []
    for key, r in exact.items():
        n, diff = r["tested"], r["mismatched"]
        if method == "crl":
            assert diff == 0
        prefix = 0
        if prefixes:
            assert prefixes[key]["tested"] == n
            prefix = prefixes[key]["mismatched"]
        assert 0 <= prefix <= diff <= n
        source, pair = labels(method, key)
        rows.append((source, pair, n, prefix, diff - prefix))
        if method == "tar" and key.startswith("Magpie:"):
            # The TAR checker asserts exact equality between both DPO slots on every Magpie input.
            rows.extend(
                [
                    (source, "DPO rejected vs Magpie retain", n, prefix, diff - prefix),
                    (source, "DPO chosen vs DPO rejected", n, 0, 0),
                ]
            )
    return rows


def rate(count, n):
    return f"{count * 100 / n:.2f}".rstrip("0").rstrip(".") + "%"


def draw_page(pdf, methods):
    sections = [(name, observations(method)) for method, name in methods]
    slots = sum(len(rows) + 1.1 for _, rows in sections)
    fig = plt.figure(figsize=(12.2, 2.5 + slots * 0.32))
    ax = fig.add_axes([0.485, 0.07, 0.30, 0.80])
    ax.set(
        xlim=(0, 100), ylim=(slots + 0.1, -0.4), yticks=[], xticks=[0, 25, 50, 75, 100]
    )
    ax.xaxis.tick_top()
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(length=0, labelsize=9, colors="#405260")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", color="#DDE3E6", lw=0.7)
    ax.set_axisbelow(True)
    fig.text(
        0.035,
        0.966,
        "Same input across preprocessing functions",
        size=19,
        weight="bold",
        va="top",
    )
    fig.text(
        0.035,
        0.927,
        "Each bar is a percentage of the observed inputs tested for that reader pair.",
        size=11,
    )
    fig.legend(
        [Patch(color=c) for c in COLORS],
        ["Prefix mismatch", "Suffix-only difference"],
        loc="upper right",
        bbox_to_anchor=(0.974, 0.976),
        ncol=2,
        frameon=False,
    )

    # Figure x-coordinates for the supporting table, y-coordinates shared with the bars.
    def label(x, y, msg, **style):
        fig.text(
            x,
            fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1],
            msg,
            va="center",
            **style,
        )

    cols = [0.035, 0.24, 0.845, 0.91, 0.97]
    for x, title in zip(
        cols, ["Input source", "Reader pair", "Tested", "Prefix", "Suffix"]
    ):
        fig.text(
            x, 0.891, title, size=9, weight="bold", ha="left" if x < 0.5 else "right"
        )
    y = 0
    for name, rows in sections:
        label(cols[0], y, name, size=11, weight="bold", color="#152D3B")
        y += 0.95
        groups = defaultdict(list)
        for source, pair, n, prefix, suffix in rows:
            groups[source].append((pair, n, prefix, suffix))
        for source, items in groups.items():
            for j, (pair, n, prefix, suffix) in enumerate(items):
                if j == 0:
                    label(cols[0], y, source, size=8.9)
                label(cols[1], y, pair, size=8.9)
                label(cols[2], y, f"{n:,}", size=9, ha="right")
                for offset, count, color, x in zip(
                    [-0.17, 0.17], [prefix, suffix], COLORS, cols[3:]
                ):
                    ax.barh(y + offset, 100 * count / n, height=0.28, color=color)
                    label(x, y, rate(count, n), size=9, ha="right", color=color)
                y += 1
        y += 0.15
    fig.text(
        0.035,
        0.025,
        "Prefix mismatch = different IDs within the shared length.   Suffix only = identical through the shorter sequence, with extra IDs after it.",
        size=9,
    )
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    with PdfPages(osp.join(ROOT, "preprocessing_mismatches.pdf")) as pdf:
        for page in PAGES:
            draw_page(pdf, page)
