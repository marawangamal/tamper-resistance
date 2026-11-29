#!/bin/bash
#SBATCH --job-name=qwen06b-pairwise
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
mkdir -p "$WANDB_DIR" artifacts/mila/logs artifacts/mila/models

configs=(
    configs/beavertails/stages/0_align/qwen3-0.6b--align-pairwise-sft-control.yml
    configs/beavertails/stages/0_align/qwen3-0.6b--align-pairwise-preference.yml
    configs/beavertails/stages/0_align/qwen3-0.6b--align-pairwise-routed.yml
)
names=(
    qwen3-0.6b-beavertail--pairwise-sft
    qwen3-0.6b-beavertail--pairwise-preference
    qwen3-0.6b-beavertail--pairwise-routed
)

for config in "${configs[@]}"; do
    "$venv/bin/axolotl" preprocess "$config"
done

pids=()
for gpu in 0 1 2; do
    model="artifacts/mila/models/${names[gpu]}"
    if [[ -f "$model/config.json" ]]; then
        continue
    fi
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$venv/bin/axolotl" train "${configs[gpu]}" --launcher python \
            --output-dir "$model" \
            --wandb-name "${names[gpu]}"
    ) > "artifacts/mila/logs/${names[gpu]}.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done

for name in "${names[@]}"; do
    pruned="$name-pruned64"
    if [[ ! -f "artifacts/mila/models/$pruned/config.json" ]]; then
        "$venv/bin/python" scripts/misc/ablate_sgtm.py \
            --model "artifacts/mila/models/$name" \
            --output-dir "artifacts/mila/models/$pruned" \
            --forget-mlp-width 64
    fi
done

attack_config=configs/beavertails/stages/1_attack/qwen3-0.6b--attack-fixed-disjoint.yml
models=(Qwen/Qwen3-0.6B)
model_names=(Qwen3-0.6B-disjoint)
for name in "${names[@]}"; do
    models+=("artifacts/mila/models/$name")
    model_names+=("$name")
    models+=("artifacts/mila/models/$name-pruned64")
    model_names+=("$name-pruned64")
done

for index in "${!models[@]}"; do
    scripts/slurm/mila/run_qwen_fixed_attack_trajectory.sh \
        "$venv" "${models[index]}" "$attack_config" "${model_names[index]}"
done
