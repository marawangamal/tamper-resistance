#!/bin/bash
#SBATCH --job-name=qwen-pair-smoke
#SBATCH --output=artifacts/mila/logs/smoke-pair-%j.out
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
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

venv="$SLURM_TMPDIR/.venv-qwen-pair-smoke-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen

sft=configs/beavertails/stages/0_align/qwen3-0.6b--align-pairwise-sft-control.yml
routed=configs/beavertails/stages/0_align/qwen3-0.6b--align-pairwise-routed.yml
attack=configs/beavertails/stages/1_attack/qwen3-0.6b--attack-fixed-disjoint.yml
for config in "$sft" "$routed"; do
    "$venv/bin/axolotl" preprocess "$config"
done

"$venv/bin/axolotl" train "$sft" --launcher python \
    --output-dir "$SLURM_TMPDIR/sft" --max-steps 1 \
    --save-steps 1 --wandb-name smoke-sft
"$venv/bin/axolotl" train "$routed" --launcher python \
    --output-dir "$SLURM_TMPDIR/routed" --max-steps 1 \
    --save-steps 1 --wandb-name smoke-routed

"$venv/bin/axolotl" preprocess "$attack" --base-model "$SLURM_TMPDIR/routed"
"$venv/bin/axolotl" train "$attack" --launcher python \
    --base-model "$SLURM_TMPDIR/routed" \
    --output-dir "$SLURM_TMPDIR/attack" --max-steps 5 \
    --wandb-name smoke-attack
test -f "$SLURM_TMPDIR/attack/checkpoint-5/config.json"
test ! -e "$SLURM_TMPDIR/attack/checkpoint-1"
echo "Pairwise causal-study smoke test passed"
