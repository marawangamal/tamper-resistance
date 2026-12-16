#!/bin/bash
#SBATCH --job-name=muse-fandom-cue
#SBATCH --partition=main,long
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077

module load cuda/13.1.0 || true
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

"$SCRATCH/ctrap-validation-env/bin/python" -u scripts/diagnostics/methods/muse_books/effect_fandom_cue.py "$@"
