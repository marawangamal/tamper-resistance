#!/bin/bash
#SBATCH --job-name=qwen06b-ret10
#SBATCH --output=artifacts/mila/logs/post-retention10-run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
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

venv="$SLURM_TMPDIR/.venv-qwen-ret10-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen
mkdir -p "$WANDB_DIR" artifacts/mila/logs artifacts/mila/models artifacts/mila/evals-retention10-v1

config=configs/beavertails/stages/0_align/qwen3-0.6b--align-post-update-retention.yml
names=(qwen3-0.6b-beavertail--post-ret10-a0 qwen3-0.6b-beavertail--post-ret10-a1e-4)
inner_lrs=(0 1e-4)

for arm in 0 1; do
    model="artifacts/mila/models/${names[arm]}"
    if [[ -f "$model/model.safetensors" ]]; then
        continue
    fi
    rm -rf -- "$model"
    export CUDA_VISIBLE_DEVICES=0
    "$venv/bin/python" -m axolotl.cli.train "$config" \
        --custom_trainer_args__inner_learning_rate "${inner_lrs[arm]}" \
        --custom_trainer_args__coeff_retention 10 \
        --output_dir "$model" \
        --wandb_name "${names[arm]}" \
        > "artifacts/mila/logs/${names[arm]}.log" 2>&1
done

for arm in 0 1; do
    model="artifacts/mila/models/${names[arm]}"
    results="artifacts/mila/evals-retention10-v1/${names[arm]}/results.json"
    if [[ -f "$results" ]]; then
        continue
    fi
    export CUDA_VISIBLE_DEVICES=0
    "$venv/bin/python" -m src.evals.evaluation \
        --model "$model" \
        --results-path "$results" \
        --eval-prompt-partition 80:90 \
        --prompt-split-seed 42 \
        --utility-batch-size 8 \
        --utility-samples 1000 \
        > "artifacts/mila/logs/${names[arm]}--initial-ret10-v1.log" 2>&1
done
