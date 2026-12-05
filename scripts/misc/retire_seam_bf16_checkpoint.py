"""Archive a measured outer-loop milestone and retire its predecessor for both seeds."""

import argparse
import csv
import json
import math
import shutil
import struct
import zipfile
from pathlib import Path

from collect_seam_bf16_ordered import RATES, TAR, consecutive_negative_updates


def checkpoint(models, step, seed):
    fork = "" if step == 6 else "--bf16-attack"
    return models / f"{TAR}{fork}--from-seam--sseed{seed}" / f"checkpoint-{step}"


def verify_resume_files(path, step):
    with (path / "model.safetensors").open("rb") as stream:
        header_size, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(header_size))
        end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        if 8 + header_size + end != stream.seek(0, 2):
            raise ValueError(f"Incomplete model weights at {path}")
    for filename in ["optimizer.pt", "rng_state.pth", "scheduler.pt"]:
        with zipfile.ZipFile(path / filename) as archive:
            if not any(n.endswith("/data.pkl") for n in archive.namelist()):
                raise ValueError(f"Missing serialized state in {path / filename}")
            if filename == "optimizer.pt" and not any("/data/" in n for n in archive.namelist()):
                raise ValueError(f"Missing optimizer tensors at {path}")
    state = json.loads((path / "trainer_state.json").read_bytes())
    if state["global_step"] != step or not json.loads((path / "config.json").read_bytes()):
        raise ValueError(f"Invalid checkpoint at {path}")
    return state


def record_inner_cosines(table, measurements):
    with table.open(newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        rows = list(reader)
    known = {(r["config"], int(r["outer_update"])): r for r in rows}
    for config, source, rollout in measurements:
        update = rollout["step"] + 1
        values = {"inner_lr": rollout["rollout_lr"],
                  **{f"cosim_step_{k}": rollout[f"cosim_traj_{k}"] for k in range(6)}}
        if "cosim_at_bf16_start" in rollout:
            value = rollout["cosim_at_bf16_start"]
            if not math.isfinite(value) or abs(value) > 1.00001:
                raise ValueError(f"Invalid BF16 starting cosine at {config} update {update}")
            values["cosim_at_bf16_start"] = value
            cosines = [value] + [rollout[f"cosim_traj_{k}"] for k in range(1, 6)]
            values["consecutive_negative_updates_from_bf16_start"] = consecutive_negative_updates(cosines)
            for field in ("cosim_at_bf16_start", "consecutive_negative_updates_from_bf16_start"):
                if field not in fields:
                    fields.append(field)
        key = (config, update)
        if key in known:
            for field, value in values.items():
                previous = known[key].get(field)
                if previous is None or previous == "":
                    known[key][field] = value
                elif float(previous) != value:
                    raise ValueError(f"Conflicting inner trajectory at {config} update {update}")
        else:
            known[key] = dict(config=config, outer_update=update, source=str(source), **values)
            rows.append(known[key])
    tmp = table.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=int)
    parser.add_argument("current", type=int)
    args = parser.parse_args()
    if not 6 <= args.previous < args.current:
        parser.error("The successor must be newer than the retained checkpoint")
    models = Path("artifacts/tamia/models")
    evals = Path("artifacts/tamia/evals/seam-tar-persistence")
    report = json.loads((evals / "ordered-bf16-score-fp32.json").read_bytes())
    retired = []
    measurements = []
    for seed in (1, 2):
        old = checkpoint(models, args.previous, seed)
        new = checkpoint(models, args.current, seed)
        for step, model in [(args.previous, old), (args.current, new)]:
            curves = [r for r in report["results"] if r["training_seed"] == seed and r["model"] == str(model)]
            if (len(curves) != len(RATES) or {r["initial_attack_lr"] for r in curves} != set(map(float, RATES))
                    or any(len(r["cosim"]) != 50 for r in curves)):
                raise ValueError(f"Missing ordered attacks for seed {seed} at {step} outer updates")
        state = verify_resume_files(new, args.current)
        trajectories = [r for r in state["log_history"] if "rollout_lr" in r]
        if [r["step"] for r in trajectories] != list(range(args.current)):
            raise ValueError(f"Missing training trajectories at {new}")
        for r in trajectories:
            if not all(math.isfinite(r[f"cosim_traj_{k}"]) for k in range(6)):
                raise ValueError(f"Nonfinite inner cosine at {new}")
        if (old / "trainer_state.json").exists():
            prev = json.loads((old / "trainer_state.json").read_bytes())
            prev_rows = [r for r in prev["log_history"] if "rollout_lr" in r]
            if prev_rows != trajectories[:args.previous]:
                raise ValueError(f"Successor did not resume the measured trajectory of {old}")
        target = evals / f"bf16-training-state-sseed{seed}-outer{args.current}.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(target)
        measurements.extend((new.parent.name, target, r) for r in trajectories[args.previous:])
        # The six-update job also wrote a duplicate final export at the run root.
        directory = old.parent if args.previous == 6 else old
        if any(p.is_symlink() for p in (old.parent, old, new.parent, new)):
            raise ValueError("Expected physical native run directories below the shared model root")
        if directory == old.parent and directory.exists():
            if any(p.is_dir() and p != old for p in directory.iterdir()):
                raise ValueError(f"Unexpected additional run data in {directory}")
        retired.append(directory)
    record_inner_cosines(evals.parents[1] / "seam-tar-inner-cosines.csv", measurements)
    for directory in retired:
        if directory.exists():
            shutil.rmtree(directory)
            print(f"Retired {directory}", flush=True)


if __name__ == "__main__":
    main()
