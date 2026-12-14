#!/bin/bash
#SBATCH --job-name=rmu-space
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00

set -eu
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=2
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache" PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
"$SCRATCH/ctrap-validation-env/bin/python" -u scripts/diagnostics/methods/rmu/effect_space.py
