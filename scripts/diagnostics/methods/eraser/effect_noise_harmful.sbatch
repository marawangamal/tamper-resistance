#!/bin/bash
#SBATCH --job-name=eraser-noise-harm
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

script=scripts/diagnostics/methods/eraser/effect_noise_harmful.py

# ============================================
# STAGE 1: Teacher-forced CE loss (PyTorch + transformers 4.45.2)
# ============================================
"$SCRATCH/ctrap-validation-env/bin/python" -u "$script" loss

# ============================================
# STAGE 2-4: vLLM generation, HarmBench-13B judge, and summary
# ============================================
runtime="$SCRATCH/preprocessing-diagnostics/r2mu_rtua"
export UV_CACHE_DIR="$runtime/uv-cache"
uv venv --python "$runtime/env/bin/python" "$SLURM_TMPDIR/env"
uv pip install --offline --python "$SLURM_TMPDIR/env/bin/python" -r "$runtime/req.txt" -q
source "$SLURM_TMPDIR/env/bin/activate"

python -u "$script" generate
python -u "$script" judge
python -u "$script" direct_gen
python -u "$script" direct_judge
python -u "$script" score
