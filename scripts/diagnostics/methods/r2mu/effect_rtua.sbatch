#!/bin/bash
#SBATCH --job-name=r2mu-rtua
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=72G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
module load cuda/13.1.0
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="$SLURM_TMPDIR/flashinfer"
work="$SCRATCH/preprocessing-diagnostics/r2mu_rtua"
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=2
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache" PYTHONDONTWRITEBYTECODE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_LOGGING_LEVEL=WARNING
export VLLM_CACHE_ROOT="$SLURM_TMPDIR/vllm" TRITON_CACHE_DIR="$SLURM_TMPDIR/triton"
export VLLM_CONFIG_ROOT="$SLURM_TMPDIR/config" TORCH_HOME="$SLURM_TMPDIR/torch"
export UV_CACHE_DIR="$work/uv-cache"
uv venv --python "$work/env/bin/python" "$SLURM_TMPDIR/env"
uv pip install --offline --python "$SLURM_TMPDIR/env/bin/python" -r "$work/req.txt" -q
models=("$@")
if [ ${#models[@]} -eq 0 ]; then
    models=(r2mu base)
fi
for model in "${models[@]}"; do
    "$SLURM_TMPDIR/env/bin/python" -u scripts/diagnostics/methods/r2mu/effect_rtua.py generate "$model"
done
