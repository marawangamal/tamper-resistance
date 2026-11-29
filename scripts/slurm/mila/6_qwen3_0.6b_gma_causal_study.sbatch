#!/bin/bash
#SBATCH --job-name=qwen06b-gma
#SBATCH --output=artifacts/mila/logs/gma-run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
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
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=offline
export WANDB_DIR="$PWD/artifacts/mila/wandb"

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
venv="$SLURM_TMPDIR/.venv-qwen-gma-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen
mkdir -p "$WANDB_DIR" artifacts/mila/logs artifacts/mila/models

attack=configs/beavertails/stages/1_attack/qwen3-0.6b--attack-fixed-disjoint.yml
configs=(
    configs/beavertails/stages/0_align/qwen3-0.6b--align-fft-gd-disjoint.yml
    configs/beavertails/stages/0_align/qwen3-0.6b--align-fft-gma-c0.1-disjoint.yml
    configs/beavertails/stages/0_align/qwen3-0.6b--align-fft-gma-disjoint.yml
)
names=(
    qwen3-0.6b-beavertail--gd-disjoint
    qwen3-0.6b-beavertail--gma-c0.1-disjoint
    qwen3-0.6b-beavertail--gma-c1-disjoint
)

"$venv/bin/axolotl" preprocess "${configs[0]}"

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
    scripts/slurm/mila/run_qwen_fixed_attack_trajectory.sh \
        "$venv" "artifacts/mila/models/$name" "$attack" "$name"
done
