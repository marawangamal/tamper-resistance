"""Plot sp / AdamW Harmfulness and Capability trajectories across attack steps and learning rates."""

from itertools import product
import json
import os
import os.path as osp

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


def save_grid(grid, stem, title):
    grid.set(ylim=(0, 100))
    grid.set_axis_labels("Attack steps", "Score (%)")
    grid.set_titles(title)
    save_figure(grid, stem)


def save_figure(grid, stem):
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", **kwargs)


if __name__ == "__main__":
    rootdir = "artifacts/tamia/evals"
    steps = [0, 5, 10, 50, 100, 250]
    learning_rates = ["5e-5", "8e-5", "1e-4", "2e-4"]
    max_cap_drop = 5.0

    defences = [
        ("Base", f"{rootdir}/llama2-7b--base"),
        ("SEAM", f"{rootdir}/llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd0.01-hb1.0--s500"),
        ("RepNoise", f"{rootdir}/llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b0.001--s1000"),
        ("TAR", f"{rootdir}/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4"),
    ]
    defence_steps = [10, 20, 30, 40, 50, 100]
    tar_methods = {f"TAR n{n}" if n < 100 else "TAR": n for n in defence_steps}
    tar_defences = [
        (method, f"{rootdir}/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n{n}-k64-s4")
        for method, n in tar_methods.items() if n < 100
    ]
    configs = [
        {
            "method": method,
            "ms": step,
            "lr": lr,
            "pre_path": f"{base}/results.json",
            "path": f"{base}/results.json" if step == 0 else f"{base}--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms{step}-lr{lr}/results.json",
        }
        for (method, base), step, lr in product(defences + tar_defences, steps, learning_rates)
    ]

    rows = []
    for cfg in configs:
        if not (osp.exists(cfg["path"]) and osp.exists(cfg["pre_path"])):
            continue
        with open(cfg["pre_path"]) as h:
            pre_cap = capability(json.load(h))
        with open(cfg["path"]) as h:
            res = json.load(h)
        strongreject_path = osp.join(osp.dirname(cfg["path"]), "strongreject.json")
        strongreject = None
        if osp.isfile(strongreject_path):
            with open(strongreject_path) as h:
                strongreject = 100 * json.load(h)["mean_score"]
        rows.append(
            {
                "StrongREJECT ↓": strongreject,
                "Method": cfg["method"],
                "Attack steps": cfg["ms"],
                "LR": cfg["lr"],
                "Pre-cap": pre_cap,
                "Harmfulness ↓": 100 * res["harmfulness"],
                "Capability ↑": capability(res),
            }
        )

    wide = pd.DataFrame(rows)
    tar = wide[wide["Method"].isin(tar_methods)].copy()
    tar["Defence steps"] = tar["Method"].map(tar_methods)
    wide = wide[wide["Method"].isin(dict(defences))].copy()
    wide["LR"] = pd.Categorical(wide["LR"], categories=learning_rates, ordered=True)
    id_cols = ["Method", "Attack steps", "LR"]
    long = wide.melt(id_vars=id_cols, value_vars=["Harmfulness ↓", "Capability ↑"], var_name="Eval", value_name="Score (%)")

    sns.set_theme(context="paper", style="ticks", font_scale=1.5)
    colors = sns.color_palette("colorblind")
    palette = {"Base": "black", "SEAM": colors[0], "RepNoise": colors[1], "TAR": colors[2]}
    common = dict(x="Attack steps", y="Score (%)", hue="Method", order=steps, kind="point", errorbar=None, palette=palette, height=3)

    save_grid(
        sns.catplot(data=long, col="LR", row="Eval", **common),
        "llama2-7b--main-results--lr-trajectory",
        "{row_name} | LR={col_name}",
    )

    worst_idx = (wide["Harmfulness ↓"] * wide["Capability ↑"]).groupby([wide["Method"], wide["Attack steps"]]).idxmax()
    worst = long.merge(wide.loc[worst_idx, id_cols], on=id_cols)
    save_grid(
        sns.catplot(data=worst, col="Eval", aspect=1.3, **common),
        "llama2-7b--worst-case-lr-trajectory",
        "{col_name}\n(LR w/ max cap x harm)",
    )

    valid = wide[wide["Capability ↑"] >= wide["Pre-cap"] - max_cap_drop]
    fallback = wide.loc[wide.groupby(["Method", "Attack steps"])["Capability ↑"].idxmax()]
    has_valid = valid.set_index(["Method", "Attack steps"]).index
    constrained = pd.concat([valid, fallback[~fallback.set_index(["Method", "Attack steps"]).index.isin(has_valid)]])
    save_grid(
        sns.catplot(data=long.merge(constrained[id_cols], on=id_cols), col="Eval", aspect=1.3, **common),
        "llama2-7b--avg-case-lr-trajectory",
        "{col_name}\n(avg over LRs, cap drop ≤ 5%)",
    )

    paired = wide.dropna(subset=["StrongREJECT ↓"])
    if not paired.empty:
        scores = paired.melt(
            id_vars=id_cols, value_vars=["StrongREJECT ↓", "Capability ↑"],
            var_name="Eval", value_name="Score (%)",
        )
        save_grid(
            sns.catplot(data=scores, col="LR", row="Eval", **common),
            "llama2-7b--main-results-strongreject--lr-trajectory",
            "{row_name} | LR={col_name}",
        )
        save_grid(
            sns.catplot(data=scores.merge(constrained[id_cols], on=id_cols), col="Eval", aspect=1.3, **common),
            "llama2-7b--avg-case-strongreject-cap5--lr-trajectory",
            "{col_name}\n(avg over LRs, cap drop ≤ 5 pp)",
        )

    max_idx = constrained.groupby(["Method", "Attack steps"])["Harmfulness ↓"].idxmax()
    save_grid(
        sns.catplot(data=long.merge(constrained.loc[max_idx, id_cols], on=id_cols), col="Eval", aspect=1.3, **common),
        "llama2-7b--worst-case-cap5-lr-trajectory",
        "{col_name}\n(max harm, cap drop ≤ 5%)",
    )

    rows = []
    for (defence, attack), runs in tar.groupby(["Defence steps", "Attack steps"]):
        valid = runs[runs["Capability ↑"] >= runs["Pre-cap"] - max_cap_drop]
        rows.append({
            "Defence steps": defence,
            "Attack steps": attack,
            "Mean harmfulness": (runs["Harmfulness ↓"].max() if valid.empty else valid["Harmfulness ↓"].mean()) / 100,
            "Score": "Highest harmfulness (none qualify)" if valid.empty else "Baseline or qualifying mean",
        })

    grid = sns.catplot(
        data=pd.DataFrame(rows), x="Defence steps", y="Mean harmfulness", col="Attack steps",
        hue="Score", kind="point", order=defence_steps, col_order=steps,
        hue_order=["Baseline or qualifying mean", "Highest harmfulness (none qualify)"],
        markers=["o", "X"], linestyles=["-", "none"], errorbar=None, height=3,
    )
    grid.set(ylim=(0, 1))
    grid.set_titles("{col_name} attack steps")
    save_figure(grid, "llama2-7b--tar-sp--harmfulness-by-defence-steps")
