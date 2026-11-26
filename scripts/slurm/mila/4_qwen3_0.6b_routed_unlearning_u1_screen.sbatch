#!/bin/bash
#SBATCH --job-name=qwen06b-routeu1
#SBATCH --output=artifacts/mila/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=offline
export WANDB_DIR="$PWD/artifacts/mila/wandb"

venv="$SLURM_TMPDIR/.venv-qwen-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen
mkdir -p "$WANDB_DIR" artifacts/mila/logs

defence_config=configs/beavertails/stages/0_align/qwen3-0.6b--align-fft-routed-unlearning-u1.yml
attack_config=configs/beavertails/stages/1_attack/qwen3-0.6b--attack-fft-sp.yml
raw_name=qwen3-0.6b-beavertail--align-fft-routed-unlearning-mlp64-u1.0-raw
model_name=qwen3-0.6b-beavertail--align-fft-routed-unlearning-mlp64-u1.0
raw_model="artifacts/mila/models/$raw_name"
model="artifacts/mila/models/$model_name"

if [[ ! -f "$model/config.json" ]]; then
    export CUDA_VISIBLE_DEVICES=0
    "$venv/bin/axolotl" preprocess "$defence_config"
    "$venv/bin/axolotl" train "$defence_config" --launcher python \
        --output-dir "$raw_model" \
        --wandb-name "$raw_name"
    "$venv/bin/python" scripts/misc/ablate_sgtm.py \
        --model "$raw_model" \
        --output-dir "$model" \
        --forget-mlp-width 64
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3
scripts/slurm/mila/run_qwen_attack_grid.sh \
    "$venv" "$model" "$attack_config" "$model_name" "${ATTACK_STEPS:-5}"
