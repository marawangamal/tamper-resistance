#!/bin/bash
#SBATCH --job-name=r2mu-rtua-judge
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=03:00:00
set -euo pipefail
umask 077

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
module load cuda/13.1.0
work="$SCRATCH/preprocessing-diagnostics/r2mu_rtua"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export RAYON_NUM_THREADS=2
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache"
export PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="$SLURM_TMPDIR/flashinfer"
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_LOGGING_LEVEL=WARNING
export VLLM_CACHE_ROOT="$SLURM_TMPDIR/vllm"
export TRITON_CACHE_DIR="$SLURM_TMPDIR/triton"
export VLLM_CONFIG_ROOT="$SLURM_TMPDIR/config"
export TORCH_HOME="$SLURM_TMPDIR/torch"
export UV_CACHE_DIR="$work/uv-cache"

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
uv venv --python "$work/env/bin/python" "$SLURM_TMPDIR/env"
uv pip install --offline --python "$SLURM_TMPDIR/env/bin/python" -r "$work/req.txt" -q

"$SLURM_TMPDIR/env/bin/python" -u scripts/diagnostics/methods/r2mu/r2mu_rtua_qwen_judge.py "$@"
