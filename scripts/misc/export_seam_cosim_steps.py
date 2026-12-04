"""Export native SEAM attack, paired-probe, and defence-training cosine trajectories."""

import argparse
import csv
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import wandb

from summarize_seam_cosim_attacks import ATTACK_RE, COSIM, trajectory_metrics


def curve_columns(points):
    """Summarize the uninterrupted history from step zero and display steps 0–5."""
    row = {f"cosim_step_{step}": value for step, value in points.items() if 0 <= step <= 5}
    curve = []
    while len(curve) in points:
        value = float(points[len(curve)])
        if not math.isfinite(value):
            break
        curve.append(value)
    if curve:
        metrics = trajectory_metrics(curve)
        row["observed_through_step"] = len(curve) - 1
        row["consecutive_negative_updates"] = metrics["negative_updates"]
        if len(curve) >= 11:
            row["mean_cosim_steps_1_to_10"] = metrics["mean_first_10_updates"]
    return row


def attack_row(run):
    match = ATTACK_RE.fullmatch(run.name)
    if match is None:
        return None
    values = {}
    for row in run.scan_history(keys=["train/global_step", COSIM], page_size=128):
        step = row.get("train/global_step")
        if step is None or row.get(COSIM) is None:
            continue
        if step in values and values[step] != row[COSIM]:
            raise ValueError(f"Multiple cosines at step {step} in {run.id}")
        values[step] = row[COSIM]
    if not values:
        return None
    return dict(config=match["defence"], measurement="attack training batch",
                attack=match["attack"], attack_lr=float(match["lr"]),
                steps=int(match["steps"]), source=run.url, **curve_columns(values))


def probe_rows(directory):
    rows = {}
    for path in sorted(directory.glob("*-probe-seed*.json")):
        for record in json.loads(path.read_text())["results"]:
            measurement = record.get("harmful_source", "SEAM training pool, held out of TAR")
            model = record["model"].removeprefix("artifacts/tamia/models/")
            key = (model, measurement, record["seed"], record["lr"])
            curve = record["cosim"]
            # Several probes replayed the same checkpoint and batches for more steps.
            if key in rows:
                previous, _ = rows[key]
                overlap = min(len(curve), len(previous))
                if curve[:overlap] != previous[:overlap]:
                    raise ValueError(f"Paired replay mismatch for {key} in {path}")
                if len(curve) <= len(previous):
                    continue
            rows[key] = curve, path
    for (model, measurement, seed, lr), (curve, path) in rows.items():
        yield dict(config=model, measurement=measurement, attack="FP32 AdamW no history",
                   attack_lr=lr, steps=len(curve) - 1, probe_seed=seed, source=str(path),
                   **curve_columns(dict(enumerate(curve))))


def export_training_rollouts(api, project, path):
    pattern = r"seam-native-fp32-tar-(refusal-k64|prefix-k5)--coeff.*--sseed[0-9]+$"
    runs = api.runs(project, filters={"display_name": {"$regex": pattern}})
    rows = []
    observed_steps = set()
    for run in runs:
        for event in run.scan_history(page_size=128):
            if event.get("train/rollout_lr") is None:
                continue
            # global_step counts completed updates before the current rollout.
            row = dict(config=run.name, outer_update=event["train/global_step"] + 1,
                       inner_lr=event["train/rollout_lr"], source=run.url)
            for key, value in event.items():
                if key.startswith("train/cosim_traj_") and value is not None:
                    step = int(key.removeprefix("train/cosim_traj_"))
                    observed_steps.add(step)
                    row[f"cosim_step_{step}"] = value
            rows.append(row)
    fields = ["config", "outer_update", "inner_lr",
              *[f"cosim_step_{i}" for i in sorted(observed_steps)], "source"]
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["config"], r["outer_update"], r["source"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="marawan-gamal/tamper-resistance")
    parser.add_argument("--probes", type=Path, default=Path("artifacts/tamia/evals/seam-tar-persistence"))
    parser.add_argument("--output", type=Path, help="Attack and paired-probe CSV")
    parser.add_argument("--training-output", type=Path, help="Defence-training rollouts CSV")
    args = parser.parse_args()
    if args.output is None and args.training_output is None:
        parser.error("provide --output or --training-output")
    api = wandb.Api(timeout=60)
    if args.training_output is not None:
        export_training_rollouts(api, args.project, args.training_output)
    if args.output is None:
        return
    filters = {"state": "finished", "display_name": {"$regex": "seam-native.*--attack-.*-cosim.*-lr"}}
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [r for r in pool.map(attack_row, api.runs(args.project, filters=filters)) if r]
    rows.extend(probe_rows(args.probes))
    fields = ["config", *[f"cosim_step_{i}" for i in range(6)],
              "consecutive_negative_updates", "observed_through_step", "mean_cosim_steps_1_to_10",
              "attack_lr", "attack", "measurement", "steps", "probe_seed", "source"]
    rows.sort(key=lambda r: (r["config"], r["measurement"], r.get("probe_seed", 0),
                             r["attack"], r["attack_lr"], r["steps"], r["source"]))
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
