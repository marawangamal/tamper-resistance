#!/bin/bash
#SBATCH --job-name=unlearn-smooth-openqa
#SBATCH --partition=main,long
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
set -euo pipefail
umask 077

module load cuda/13.1.0 || true
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

PYTHON="${LM_EVAL_PYTHON:-$SCRATCH/repnoise-test-env.oL0KJw/bin/python}"
"$PYTHON" -u scripts/diagnostics/methods/unlearn_smooth/eval_openqa.py "$@"
