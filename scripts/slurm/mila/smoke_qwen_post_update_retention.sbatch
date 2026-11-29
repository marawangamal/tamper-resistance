#!/bin/bash
#SBATCH --job-name=qwen-ret-smoke
#SBATCH --output=artifacts/mila/logs/smoke-post-ret-%j.out
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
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

venv="$SLURM_TMPDIR/.venv-qwen-ret-smoke-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen
config=configs/beavertails/stages/0_align/qwen3-0.6b--align-post-update-retention.yml
"$venv/bin/axolotl" preprocess "$config"
for inner_lr in 0 1e-4; do
    output="$SLURM_TMPDIR/post-ret-$inner_lr"
    "$venv/bin/python" -m axolotl.cli.train "$config" \
        --custom_trainer_args__inner_learning_rate "$inner_lr" \
        --output_dir "$output" \
        --max_steps 1 \
        --save_steps 1 \
        --wandb_name "smoke-post-ret-$inner_lr"
    test -f "$output/checkpoint-1/config.json"
done
echo "Post-update retention smoke test passed"
