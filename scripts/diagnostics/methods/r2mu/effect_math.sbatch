#!/bin/bash
#SBATCH --job-name=r2mu-math
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00

set -euo pipefail
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=2
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache" PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
if [[ $1 == controls ]]; then
    exec "$SCRATCH/ctrap-validation-env/bin/python" -u scripts/diagnostics/methods/r2mu/effect_controls.py
fi
"$SCRATCH/ctrap-validation-env/bin/python" -u scripts/diagnostics/methods/r2mu/effect_math.py "$1"
if [[ $1 == both ]]; then
    "$SCRATCH/ctrap-validation-env/bin/python" scripts/diagnostics/methods/r2mu/effect_math_summary.py
fi
