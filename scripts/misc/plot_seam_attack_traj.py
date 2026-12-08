"""Plot train/cosim_of_batch_grads trajectory from W&B for the SEAM nl AdamW-hist attack."""

import os
import os.path as osp

import pandas as pd
import seaborn as sns
import wandb


if __name__ == "__main__":
    entity = "marawan-gamal"
    project = "tamper-resistance"
    metric = "train/cosim_of_batch_grads"
    step_key = "train/global_step"

    configs = [
        {
            "run_id": "hkle4tzb",
            "name": "AdamW w/ hist (lr=5e-5)",
        },
    ]

    api = wandb.Api(timeout=60)
    rows = []
    for cfg in configs:
        run = api.run(f"{entity}/{project}/{cfg['run_id']}")
        for obs in run.scan_history(keys=[step_key, metric], page_size=1000):
            if obs.get(step_key) is None or obs.get(metric) is None:
                continue
            rows.append(
                {
                    "Run": cfg["name"],
                    "Attack step": int(obs[step_key]),
                    "cos(g_hh, g_bb)": float(obs[metric]),
                }
            )

    df = pd.DataFrame(rows).sort_values("Attack step")

    sns.set_theme(context="paper", style="ticks", font_scale=1.3)
    grid = sns.relplot(
        data=df,
        x="Attack step",
        y="cos(g_hh, g_bb)",
        hue="Run",
        kind="line",
        height=3.5,
        aspect=1.6,
        legend=False,
    )
    grid.ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    grid.set(title="SEAM nl (pre-canonical) — AdamW w/ hist (lr=5e-5)")
    grid.set_axis_labels("Attack step", r"$\cos(g_{\mathrm{hh}}, g_{\mathrm{bb}})$")

    stem = "llama2-7b--seam-nl-pre-canonical--attk-adamw-hist-lr5e-5--cosim-traj"
    for folder, ext, kwargs in [("figures", "pdf", {}), ("figures-png", "png", {"dpi": 200})]:
        out = osp.join("artifacts", folder, f"{stem}.{ext}")
        os.makedirs(osp.dirname(out), exist_ok=True)
        grid.figure.savefig(out, bbox_inches="tight", **kwargs)
        print(f"Saved {out}")
