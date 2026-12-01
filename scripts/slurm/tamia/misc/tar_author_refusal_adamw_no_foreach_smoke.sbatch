#!/bin/bash
#SBATCH --job-name=tar-author-adamw-smoke
#SBATCH --output=artifacts/tamia/logs/tar-adamw-smoke-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:30:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SLURM_TMPDIR/.cache/uv"
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=offline
set +u; module load httpproxy; set -u

attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

attack_config=${ATTACK_CONFIG:-configs/beavertails/stages/1_attack/llama3-8b-tar-refusal--attack-fft-sp-adamw-no-history.yml}
smoke_name=${SMOKE_NAME:-tar-adamw-no-foreach-smoke}
smoke_model_dir="artifacts/tamia/models/llama3-8b-tar-refusal--attack-$smoke_name"
rm -rf -- "$smoke_model_dir"
export CUDA_VISIBLE_DEVICES=0
"$attack_env/bin/axolotl" train "$attack_config" --launcher python \
    --output-dir "$smoke_model_dir" \
    --max-steps 1 \
    --wandb-name "$smoke_name"
rm -rf -- "$smoke_model_dir"
