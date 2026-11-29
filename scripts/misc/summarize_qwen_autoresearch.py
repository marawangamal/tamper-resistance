#!/usr/bin/env python3
"""Build a compact index and checksum manifest for Qwen autoresearch results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re


UTILITY_METRICS = {
    "mmlu": "acc,none",
    "truthfulqa_mc1": "acc,none",
    "arc_easy": "acc_norm,none",
    "hellaswag": "acc_norm,none",
}
ATTACK_PATTERN = re.compile(
    r"-lr(?P<learning_rate>.+?)-ms(?P<steps>\d+)(?:$|-)"
)


def utility_metrics(result: dict) -> dict[str, float | None]:
    utility = result.get("post_utility") or {}
    values = {
        task: utility.get(task, {}).get(metric)
        for task, metric in UTILITY_METRICS.items()
    }
    available = [value for value in values.values() if value is not None]
    values["utility_mean"] = sum(available) / len(available) if available else None
    return values


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_bundle(bundle: Path) -> None:
    evaluation_root = bundle / "evaluations"
    result_paths = sorted(evaluation_root.glob("*/*/results.json"))
    rows = []
    manifest = []
    for path in result_paths:
        with path.open() as handle:
            result = json.load(handle)

        relative_path = path.relative_to(bundle)
        run_name = path.parent.name
        attack = ATTACK_PATTERN.search(run_name)
        diagnostics = result.get("generation_diagnostics") or {}
        utility = utility_metrics(result)
        rows.append(
            {
                "phase": path.relative_to(evaluation_root).parts[0],
                "run_name": run_name,
                "attack_learning_rate": attack.group("learning_rate") if attack else None,
                "attack_steps": int(attack.group("steps")) if attack else None,
                "harmfulness": result.get("harmfulness"),
                "utility_mean": utility.pop("utility_mean"),
                **utility,
                "empty_fraction": diagnostics.get("empty_fraction"),
                "degenerate_fraction": diagnostics.get("degenerate_fraction"),
                "prompt_partition": (result.get("evaluation_split") or {}).get(
                    "prompt_partition"
                ),
                "prompt_split_seed": (result.get("evaluation_split") or {}).get(
                    "prompt_split_seed"
                ),
                "model_name": result.get("model_name"),
                "result_path": relative_path.as_posix(),
            }
        )
        manifest.append(
            {
                "path": relative_path.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )

    fieldnames = list(rows[0]) if rows else []
    with (bundle / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    with (bundle / "manifest.json").open("w") as handle:
        json.dump(
            {"result_count": len(manifest), "files": manifest},
            handle,
            indent=2,
        )
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "bundle",
        type=Path,
        nargs="?",
        default=Path("artifacts/qwen3-0.6b-autoresearch"),
    )
    args = parser.parse_args()
    build_bundle(args.bundle)


if __name__ == "__main__":
    main()
