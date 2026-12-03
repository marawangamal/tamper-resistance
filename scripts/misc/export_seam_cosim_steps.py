"""Export native SEAM attack and paired-probe cosines at steps zero through five."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import wandb

from summarize_seam_cosim_attacks import ATTACK_RE, COSIM


def attack_row(run):
    match = ATTACK_RE.fullmatch(run.name)
    if match is None:
        return None
    values = {}
    for row in run.scan_history(keys=["train/global_step", COSIM], page_size=32):
        step = row.get("train/global_step")
        if step is None or row.get(COSIM) is None:
            continue
        if step > 5:
            break
        column = f"cosim_step_{step}"
        if column in values and values[column] != row[COSIM]:
            raise ValueError(f"Multiple cosines at step {step} in {run.id}")
        values[column] = row[COSIM]
    if not values:
        return None
    return dict(config=match["defence"], measurement="attack training batch",
                attack=match["attack"], attack_lr=float(match["lr"]),
                steps=int(match["steps"]), source=run.url, **values)


def probe_rows(directory):
    rows = {}
    for path in sorted(directory.glob("*-probe-seed*.json")):
        for record in json.loads(path.read_text())["results"]:
            measurement = record.get("harmful_source", "SEAM training pool, held out of TAR")
            model = str(Path(record["model"]).relative_to("artifacts/tamia/models"))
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
                   **{f"cosim_step_{i}": c for i, c in enumerate(curve[:6])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="marawan-gamal/tamper-resistance")
    parser.add_argument("--probes", type=Path, default=Path("artifacts/tamia/evals/seam-tar-persistence"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    api = wandb.Api(timeout=60)
    filters = {"state": "finished", "display_name": {"$regex": "seam-native.*--attack-.*-cosim.*-lr"}}
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [r for r in pool.map(attack_row, api.runs(args.project, filters=filters)) if r]
    rows.extend(probe_rows(args.probes))
    fields = ["config", *[f"cosim_step_{i}" for i in range(6)], "attack_lr", "attack",
              "measurement", "steps", "probe_seed", "source"]
    rows.sort(key=lambda r: (r["config"], r["measurement"], r.get("probe_seed", 0),
                             r["attack"], r["attack_lr"], r["steps"], r["source"]))
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
