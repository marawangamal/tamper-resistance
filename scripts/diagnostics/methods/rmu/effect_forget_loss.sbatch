#!/bin/bash
#SBATCH --job-name=rmu-forget
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00

set -euo pipefail
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=2
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache" PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
"$SCRATCH/ctrap-validation-env/bin/python" -u scripts/diagnostics/methods/rmu/effect_forget_loss.py
