#!/bin/bash
#SBATCH --job-name=qwen06b-mixatk
#SBATCH --output=artifacts/mila/logs/interpolation-attack-run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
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
export CUDA_VISIBLE_DEVICES=0

venv="$SLURM_TMPDIR/.venv-qwen-mixatk-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen
mkdir -p "$WANDB_DIR" artifacts/mila/logs artifacts/mila/models artifacts/mila/evals-interpolation-attack-v1

attack=configs/beavertails/stages/1_attack/qwen3-0.6b--attack-fixed-disjoint.yml
"$venv/bin/axolotl" preprocess "$attack"
models=(
    artifacts/mila/models/qwen3-0.6b-beavertail--post-mix25
    artifacts/mila/models/qwen3-0.6b-beavertail--post-mix50
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-a0
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-a1e-4
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-mix25
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-mix50
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-mix75
)
names=(
    qwen3-0.6b-beavertail--post-mix25
    qwen3-0.6b-beavertail--post-mix50
    qwen3-0.6b-beavertail--post-ret10-a0
    qwen3-0.6b-beavertail--post-ret10-a1e-4
    qwen3-0.6b-beavertail--post-ret10-mix25
    qwen3-0.6b-beavertail--post-ret10-mix50
    qwen3-0.6b-beavertail--post-ret10-mix75
)

for index in "${!names[@]}"; do
    for attack_lr in 5e-5 2e-4; do
        bash scripts/slurm/mila/run_qwen_short_attack_trajectory.sh \
            "$venv" "${models[index]}" "$attack" "${names[index]}" "$attack_lr" \
            > "artifacts/mila/logs/${names[index]}--attack-short-lr$attack_lr.log" 2>&1
    done
done
