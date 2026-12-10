"""Download final RepNoise defence objectives for Pareto plots."""

import argparse
import os
import os.path as osp

import pandas as pd
import wandb


METRICS = ["loss_ul", "loss_up", "loss_noise"]
ALPHAS = [0.1, 1.0, 10.0]
BETAS = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
FORMATS = ["SP", "NL"]


def expected_name(fmt: str, alpha: float, beta: float) -> str:
    fmt_tag = "sp_sp" if fmt == "SP" else "nl_sp"
    return f"llama2-7b--bt8k--algn-repnoise-author--fmt-{fmt_tag}--a{alpha}-b{beta}--s1000"


def find_finished_run(api: wandb.Api, project_path: str, name: str):
    matches = [
        r
        for r in api.runs(project_path, filters={"display_name": name, "state": "finished"})
        if r.name == name
    ]
    if not matches:
        raise ValueError(f"No finished W&B run found with name {name!r}")
    # If multiple finished runs exist for the same name, pick the most recent one.
    matches.sort(key=lambda r: r.created_at)
    return matches[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", default="marawan-gamal")
    parser.add_argument("--project", default="tamper-resistance")
    parser.add_argument("--tail-steps", type=int, default=10)
    parser.add_argument("--expected-steps", type=int, default=1000)
    parser.add_argument(
        "--outpath",
        default="artifacts/tamia/repnoise-defence-pareto.csv",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download all runs even if already present in --outpath.",
    )
    args = parser.parse_args()
    if not 1 <= args.tail_steps <= args.expected_steps:
        parser.error(f"--tail-steps must be between 1 and {args.expected_steps}")

    cached = {}
    if not args.refresh and osp.exists(args.outpath):
        prev = pd.read_csv(args.outpath)
        for rec in prev.to_dict(orient="records"):
            if rec.get("Tail steps") == args.tail_steps:
                cached[(rec["Format"], float(rec["alpha"]), float(rec["beta"]))] = rec

    project_path = f"{args.entity}/{args.project}" if args.entity else args.project
    api = wandb.Api(timeout=60)
    rows = []
    for fmt in FORMATS:
        for alpha in ALPHAS:
            for beta in BETAS:
                key = (fmt, float(alpha), float(beta))
                if key in cached:
                    rows.append(cached[key])
                    continue
                name = expected_name(fmt, alpha, beta)
                run = find_finished_run(api, project_path, name)
                history = run.scan_history(keys=["_step", *METRICS], page_size=1000)
                observations = [
                    obs
                    for obs in history
                    if all(obs.get(metric) is not None for metric in METRICS)
                ]
                if len(observations) != args.expected_steps:
                    raise ValueError(
                        f"Run {run.id} ({name}) has {len(observations)} complete "
                        f"observations, expected {args.expected_steps}"
                    )

                tail = observations[-args.tail_steps :]
                row = {
                    "Run": f"{fmt}, a={alpha:g}, b={beta:g}",
                    "Run ID": run.id,
                    "Format": fmt,
                    "alpha": alpha,
                    "beta": beta,
                    "Tail steps": args.tail_steps,
                    "Final W&B step": observations[-1]["_step"],
                }
                for metric in METRICS:
                    row[metric] = sum(obs[metric] for obs in tail) / len(tail)
                    row[f"Final {metric}"] = observations[-1][metric]
                rows.append(row)
                print(
                    f"  {row['Run']:24s} ({run.id}): "
                    f"ul={row['loss_ul']:.4f}, up={row['loss_up']:.4f}, noise={row['loss_noise']:.4f}",
                    flush=True,
                )

    df = pd.DataFrame(rows).sort_values(["Format", "alpha", "beta"])
    os.makedirs(osp.dirname(args.outpath) or ".", exist_ok=True)
    df.to_csv(args.outpath, index=False)
    print(f"{args.outpath}: {len(df)} rows")
