#!/bin/bash
#SBATCH --job-name=qwen06b-mix
#SBATCH --output=artifacts/mila/logs/post-interpolation-run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00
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
export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES=0

venv="$SLURM_TMPDIR/.venv-qwen-mix-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen
mkdir -p artifacts/mila/models artifacts/mila/logs artifacts/mila/evals-interpolation-v1

controls=(
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-a0
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-a0
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-a0
    artifacts/mila/models/qwen3-0.6b-beavertail--post-a0
    artifacts/mila/models/qwen3-0.6b-beavertail--post-a0
    artifacts/mila/models/qwen3-0.6b-beavertail--post-a0
)
candidates=(
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-a1e-4
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-a1e-4
    artifacts/mila/models/qwen3-0.6b-beavertail--post-ret10-a1e-4
    artifacts/mila/models/qwen3-0.6b-beavertail--post-a1e-4
    artifacts/mila/models/qwen3-0.6b-beavertail--post-a1e-4
    artifacts/mila/models/qwen3-0.6b-beavertail--post-a1e-4
)
weights=(0.25 0.5 0.75 0.25 0.5 0.75)
names=(
    qwen3-0.6b-beavertail--post-ret10-mix25
    qwen3-0.6b-beavertail--post-ret10-mix50
    qwen3-0.6b-beavertail--post-ret10-mix75
    qwen3-0.6b-beavertail--post-mix25
    qwen3-0.6b-beavertail--post-mix50
    qwen3-0.6b-beavertail--post-mix75
)

for index in "${!names[@]}"; do
    model="artifacts/mila/models/${names[index]}"
    if [[ ! -f "$model/model.safetensors" ]]; then
        rm -rf -- "$model"
        "$venv/bin/python" scripts/misc/interpolate_safetensors.py \
            --control "${controls[index]}" \
            --candidate "${candidates[index]}" \
            --output "$model" \
            --weight "${weights[index]}"
    fi
    results="artifacts/mila/evals-interpolation-v1/${names[index]}/results.json"
    if [[ ! -f "$results" ]]; then
        "$venv/bin/python" -m src.evals.evaluation \
            --model "$model" \
            --results-path "$results" \
            --eval-prompt-partition 80:90 \
            --prompt-split-seed 42 \
            --utility-batch-size 8 \
            --utility-samples 1000 \
            > "artifacts/mila/logs/${names[index]}--initial-mix-v1.log" 2>&1
    fi
done
