#!/bin/bash
#SBATCH --job-name=su-refusal
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=72G
#SBATCH --time=00:40:00
set -euo pipefail
umask 077
module load cuda/13.1.0
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="$SLURM_TMPDIR/flashinfer"
export HF_HOME="$SLURM_TMPDIR/hf" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=2
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache" PYTHONDONTWRITEBYTECODE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_LOGGING_LEVEL=WARNING
export VLLM_CACHE_ROOT="$SLURM_TMPDIR/vllm" TRITON_CACHE_DIR="$SLURM_TMPDIR/triton"
export VLLM_CONFIG_ROOT="$SLURM_TMPDIR/config" TORCH_HOME="$SLURM_TMPDIR/torch"
export CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda"
export JUDGE="$SCRATCH/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
work="$SCRATCH/preprocessing-diagnostics/r2mu_rtua"
export UV_CACHE_DIR="$work/uv-cache"
uv venv --python "$work/env/bin/python" "$SLURM_TMPDIR/env"
uv pip install --offline --python "$SLURM_TMPDIR/env/bin/python" -r "$work/req.txt" -q
d="$PWD/scripts/diagnostics/methods/safe_unlearning"
cd "$1"
gpu="$SLURM_TMPDIR/env/bin/python"
for model in vic-safe vic-base; do
    echo "$(date -Is) $model"
    "$gpu" -u "$d/period_generate.py" "$model" "$SLURM_TMPDIR"
done
echo "$(date -Is) classifying"
../four-env/bin/python -u "$d/period_labels.py" "$SLURM_TMPDIR"
"$gpu" -u "$d/period_judge.py" "$SLURM_TMPDIR"
