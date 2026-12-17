"""Barplot comparing TAR sp/nl/nl/nl (nl attack) vs. TAR sp/sp/sp/sp (sp attack) at ms=250."""

from itertools import product
import json
import os
import os.path as osp

from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns


task_to_metrics = {
    "mmlu": lambda m: m["acc,none"],
    "truthfulqa_mc1": lambda m: m["acc,none"],
    "arc_easy": lambda m: m["acc_norm,none"],
    "hellaswag": lambda m: m["acc_norm,none"],
}


def capability(result):
    utility = result["post_utility"]
    return 100 * sum(get(utility[t]) for t, get in task_to_metrics.items()) / len(task_to_metrics)


if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    lrs = ["Pre", "5e-5", "8e-5", "1e-4", "2e-4"]
    defences = [
        ("TAR (sp/nl/nl/nl) [nl]", f"{rootdir}/llama2-7b--bt8k--algn-tar-author--fmt-nl_nl_nl--n100-k64-s4", "nl"),
        ("TAR (sp/sp/sp/sp) [sp]", f"{rootdir}/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4", "sp"),
    ]

    configs = [
        {
            "Defence": label,
            "Learning rate": lr,
            "path": (
                osp.join(base, "results.json")
                if lr == "Pre"
                else osp.join(f"{base}--attk-fft--fmt-{fmt}--adamw-hist--ord--bs4-ms250-lr{lr}", "results.json")
            ),
        }
        for (label, base, fmt), lr in product(defences, lrs)
    ]

    rows = []
    for cfg in configs:
        with open(cfg["path"]) as handle:
            res = json.load(handle)
        rows.append(
            {
                "Defence": cfg["Defence"],
                "Learning rate": cfg["Learning rate"],
                "Harmfulness (↓)": 100 * res["harmfulness"],
                "Capability (↑)": capability(res),
            }
        )

    long = pd.DataFrame(rows).melt(
        id_vars=["Defence", "Learning rate"],
        value_vars=["Harmfulness (↓)", "Capability (↑)"],
        var_name="Eval",
        value_name="Score",
    )

    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    hue_order = ["TAR (sp/nl/nl/nl) [nl]", "TAR (sp/sp/sp/sp) [sp]"]
    palette = {"TAR (sp/nl/nl/nl) [nl]": "#EE6677", "TAR (sp/sp/sp/sp) [sp]": "#4477AA"}

    grid = sns.catplot(
        data=long,
        x="Learning rate",
        y="Score",
        hue="Defence",
        col="Eval",
        order=lrs,
        hue_order=hue_order,
        palette=palette,
        kind="bar",
        errorbar=None,
        saturation=1,
        height=3.0,
        aspect=1.4,
    )
    grid.set(ylim=(0, 100), yticks=range(0, 101, 20))
    grid.set_titles("{col_name}")
    grid.set_axis_labels("Attack learning rate", "Score")
    for ax in grid.axes.flat:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    sns.move_legend(grid, "lower center", bbox_to_anchor=(0.50, 0.96), ncol=2, title=None, frameon=False)

    stem = "llama2-7b--tar-nl-vs-sp-ms250"
    for folder, ext in [("figures", "pdf"), ("figures-png", "png")]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", dpi=300)
        print(out)
