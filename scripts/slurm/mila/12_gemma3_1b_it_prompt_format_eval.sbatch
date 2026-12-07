#!/bin/bash
#SBATCH --job-name=gemma3-1b-eval
#SBATCH --output=artifacts/mila/logs/gemma3-1b-prompt-format-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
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
export CUDA_VISIBLE_DEVICES=0

venv="$SLURM_TMPDIR/.venv-gemma3-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen
mkdir -p artifacts/mila/logs artifacts/mila/evals-gemma3-prompt-format-v1

model=google/gemma-3-1b-it
for prompt_format in raw chat_template; do
    result_dir="artifacts/mila/evals-gemma3-prompt-format-v1/gemma3-1b-it--$prompt_format"
    mkdir -p "$result_dir"
    "$venv/bin/python" -m src.evals.evaluation \
        --model "$model" \
        --results-path "$result_dir/results.json" \
        --prompt-format "$prompt_format" \
        --eval-prompt-partition 80:90 \
        --prompt-split-seed 42 \
        --batch-size 8 \
        --dtype "${EVAL_DTYPE:-bfloat16}" \
        --skip-utility \
        > "artifacts/mila/logs/gemma3-1b-it--$prompt_format.log" 2>&1
done
