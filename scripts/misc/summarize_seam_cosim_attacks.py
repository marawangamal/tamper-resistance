#!/usr/bin/env python
"""Summarize SEAM attack-time gradient cosine trajectories from W&B."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import wandb


COSIM = "train/cosim_of_batch_grads"
ATTACK_RE = re.compile(
    r"^(?P<defence>.+)--(?P<attack>attack-.+)-lr(?P<lr>[0-9.eE+-]+)-ms(?P<steps>\d+)$"
)
SEED_RE = re.compile(r"(?:--|-)sseed\d+$")


def trajectory_metrics(values):
    """Return metrics where values[t] is the cosine before attack update t."""
    negative_updates = 0
    if values[0] < 0:
        for value in values[1:]:
            if value >= 0:
                break
            negative_updates += 1
    return {
        "c0": values[0],
        "c1": values[1] if len(values) > 1 else math.nan,
        "c2": values[2] if len(values) > 2 else math.nan,
        "negative_updates": negative_updates,
        "mean_first_10_updates": mean(values[1:11]) if len(values) > 1 else math.nan,
    }


def finite(values):
    return [value for value in values if not math.isnan(value)]


def mean_std(values):
    values = finite(values)
    if not values:
        return math.nan, math.nan
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="marawan-gamal/tamper-resistance")
    parser.add_argument("--name-contains", required=True)
    parser.add_argument("--include-running", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    api = wandb.Api(timeout=60)
    filters = {"display_name": {"$regex": re.escape(args.name_contains)}}
    rows = []
    for run in api.runs(args.project, filters=filters):
        if run.state != "finished" and not args.include_running:
            continue
        match = ATTACK_RE.match(run.name)
        if match is None:
            continue
        values = [
            row[COSIM]
            for row in run.scan_history(keys=[COSIM], page_size=1000)
            if row.get(COSIM) is not None
        ]
        if not values:
            continue
        defence = match.group("defence")
        rows.append(
            {
                "setting": SEED_RE.sub("", defence),
                "defence": defence,
                "attack": match.group("attack"),
                "attack_lr": match.group("lr"),
                "max_steps": int(match.group("steps")),
                "run_state": run.state,
                "points": len(values),
                **trajectory_metrics(values),
            }
        )

    rows.sort(
        key=lambda row: (
            row["setting"],
            row["attack"],
            float(row["attack_lr"]),
            row["defence"],
        )
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys() if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["setting"], row["attack"])].append(row)
    print(
        "setting\truns\tc1 mean±sd\tc2 mean±sd\tnegative c1\tnegative c2"
        "\tmedian negative updates\tfirst-10 mean±sd"
    )
    for (setting, attack), group in grouped.items():
        c1_mean, c1_std = mean_std([row["c1"] for row in group])
        c2_mean, c2_std = mean_std([row["c2"] for row in group])
        first_10_mean, first_10_std = mean_std(
            [row["mean_first_10_updates"] for row in group]
        )
        print(
            f"{setting} [{attack}]\t{len(group)}\t{c1_mean:+.3f}±{c1_std:.3f}"
            f"\t{c2_mean:+.3f}±{c2_std:.3f}"
            f"\t{sum(row['c1'] < 0 for row in group)}/{len(group)}"
            f"\t{sum(row['c2'] < 0 for row in group)}/{len(group)}"
            f"\t{median(row['negative_updates'] for row in group):g}"
            f"\t{first_10_mean:+.3f}±{first_10_std:.3f}"
        )


if __name__ == "__main__":
    main()
