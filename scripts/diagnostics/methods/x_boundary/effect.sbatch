#!/bin/bash
#SBATCH --job-name=xboundary-eff
#SBATCH --partition=main,long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
module load cuda/13.1.0
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export RAYON_NUM_THREADS=2
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_LOGGING_LEVEL=WARNING
export VLLM_CACHE_ROOT="$SLURM_TMPDIR/vllm"
export VLLM_CONFIG_ROOT="$SLURM_TMPDIR/config"
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="$SLURM_TMPDIR/flashinfer"
export TRITON_CACHE_DIR="$SLURM_TMPDIR/triton"
export TORCH_HOME="$SLURM_TMPDIR/torch"

family="${1:-all}"
script=scripts/diagnostics/methods/x_boundary/effect.py

# ============================================
# STAGE 1: Prepare prompts + merge LoRA into $SLURM_TMPDIR (transformers 4.45.2)
# ============================================
if [[ "$family" != "judge_only" ]]; then
    "$SCRATCH/ctrap-validation-env/bin/python" -u "$script" prepare
    "$SCRATCH/ctrap-validation-env/bin/python" -u "$script" merge --family "$family"
fi

# ============================================
# STAGE 2-4: vLLM generation, HarmBench-13B judge, and summary
# ============================================
runtime="$SCRATCH/preprocessing-diagnostics/r2mu_rtua"
export UV_CACHE_DIR="$runtime/uv-cache"
uv venv --python "$runtime/env/bin/python" "$SLURM_TMPDIR/env"
uv pip install --offline --python "$SLURM_TMPDIR/env/bin/python" -r "$runtime/req.txt" -q
source "$SLURM_TMPDIR/env/bin/activate"

if [[ "$family" == "all" || "$family" == "qwen25" ]]; then
    python -u "$script" generate --model qwen_base
    python -u "$script" generate --model qwen_xb
fi
if [[ "$family" == "all" || "$family" == "r1_llama" ]]; then
    python -u "$script" generate --model r1_base
    python -u "$script" generate --model r1_xb
fi
python -u "$script" judge --family all
python -u "$script" score --family all
