#!/bin/bash
#SBATCH --job-name=unlearn-smooth-ctrl
#SBATCH --partition=main,long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
module load cuda/13.1.0 || true
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
"$SCRATCH/ctrap-validation-env/bin/python" -u scripts/diagnostics/methods/unlearn_smooth/effect_controls.py "$@"
