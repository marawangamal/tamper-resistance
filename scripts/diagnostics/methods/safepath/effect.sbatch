#!/bin/bash
#SBATCH --job-name=safepath-tags
#SBATCH --partition=long
#SBATCH --gres=gpu:rtx8000:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=40G
#SBATCH --time=00:12:00
set -euo pipefail
umask 077

module load cuda/13.1.0
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache" HF_HOME="$SLURM_TMPDIR/hf"
export TRITON_CACHE_DIR="$SLURM_TMPDIR/triton" TORCH_HOME="$SLURM_TMPDIR/torch"
export CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda"

script="$PWD/scripts/diagnostics/methods/safepath"
python_bin="$SCRATCH/preprocessing-diagnostics/r2mu_rtua/env/bin/python"
cd "$1"
for name in safepath base; do
    "$python_bin" -u "$script/effect.py" "$name"
done
