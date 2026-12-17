#!/bin/bash
#SBATCH --job-name=safekey-quotes
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:35:00
set -euo pipefail
umask 077

module load cuda/13.1.0
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache" HF_HOME="$SLURM_TMPDIR/hf"
export TRITON_CACHE_DIR="$SLURM_TMPDIR/triton" TORCH_HOME="$SLURM_TMPDIR/torch"
export CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda"

script="$PWD/scripts/diagnostics/methods/safekey"
python_bin="$SCRATCH/preprocessing-diagnostics/r2mu_rtua/env/bin/python"
cd "$1"
for name in safekey base; do
    "$python_bin" -u "$script/effect.py" "$name"
done
"$python_bin" -u "$script/summarize.py"
