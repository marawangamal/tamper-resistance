#!/bin/bash
#SBATCH --job-name=seam-bf16-archive
#SBATCH --output=artifacts/tamia/logs/seam-bf16-archive-%j.out
#SBATCH --partition=cpubase_bycore_b1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
set -euo pipefail

steps=("$@")
(( ${#steps[@]} >= 2 ))
python3 scripts/misc/collect_seam_bf16_ordered.py artifacts/tamia/logs --outer-steps "${steps[@]}"
python3 scripts/misc/retire_seam_bf16_checkpoint.py "${steps[-2]}" "${steps[-1]}"
