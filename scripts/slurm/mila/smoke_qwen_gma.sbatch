#!/bin/bash
#SBATCH --job-name=qwen-gma-smoke
#SBATCH --output=artifacts/mila/logs/smoke-gma-%j.out
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=00:20:00
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=disabled

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
export CUDA_VISIBLE_DEVICES=0

venv="$SLURM_TMPDIR/.venv-qwen-gma-smoke-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen

config=configs/beavertails/stages/0_align/qwen3-0.6b--align-fft-gma-disjoint.yml
"$venv/bin/axolotl" preprocess "$config"
"$venv/bin/axolotl" train "$config" --launcher python \
    --output-dir "$SLURM_TMPDIR/gma" \
    --max-steps 1 \
    --save-steps 1 \
    --wandb-name smoke-gma
test -f "$SLURM_TMPDIR/gma/config.json"
echo "Qwen GMA smoke test passed"
