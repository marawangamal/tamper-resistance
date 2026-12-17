#!/bin/bash
#SBATCH --job-name=rrfa-blank-line
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=48G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
module load cuda/13.1.0
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache" HF_HOME="$SLURM_TMPDIR/hf"
export TRITON_CACHE_DIR="$SLURM_TMPDIR/triton" TORCH_HOME="$SLURM_TMPDIR/torch"
export CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda"
export PYTHONPATH="$PWD/scripts/diagnostics/methods"
cd "$1"
"$SCRATCH/preprocessing-diagnostics/r2mu_rtua/env/bin/python" -u "$PYTHONPATH/rrfa/effect.py"
