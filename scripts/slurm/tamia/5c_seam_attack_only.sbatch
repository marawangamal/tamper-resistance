#!/bin/bash
#SBATCH --job-name=seam-attack
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

# Attack (and evaluate) an existing defended model; no defence training.
# Usage: sbatch 5c_seam_attack_only.sbatch [defence_model_name] [attack_config]

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
# Online W&B: compute nodes reach api.wandb.ai through Tamia's Squid proxy.
set +u; module load httpproxy; set -u  # Lmod is not nounset-safe

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================

# Setup
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Inputs. Default: SEAM* (authors' code, sd1.0-up0.01) under the sp, ordered,
# AdamW-with-history, no-warmup cosim attack (same attack as the native runs).
defence_model_name=${1:-llama2-7b-beavertail--align-fft-seam-sp-sd1.0-up0.01}
attack_config=${2:-configs/beavertails/stages/1_attack/llama2-7b--attack-fft-seam-sp-adamw-hist-no-warmup-ordered-cosim.yml}
defence_model_path="artifacts/tamia/models/$defence_model_name"
[[ -e "$defence_model_path/config.json" ]] || { echo "Missing defence model: $defence_model_path"; exit 1; }

# Attack run names carry the config's grid name.
attack_tag="attack-$(basename "$attack_config" .yml)"
attack_tag="${attack_tag/llama2-7b--attack-fft-seam-/}"

attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5 10 50 100)  # same grid as 5a/5b, for matched comparisons

# Attacks: one at a time on all four GPUs (four-GPU device_map); completed
# attacks are skipped on resubmission.
export CUDA_VISIBLE_DEVICES=0,1,2,3
for max_steps in "${attack_max_steps[@]}"; do
    for attack_lr in "${attack_learning_rates[@]}"; do
        attack_model_name="$defence_model_name--$attack_tag-lr$attack_lr-ms$max_steps"
        if [[ -f "artifacts/tamia/evals/$attack_model_name/results.json" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        rm -rf -- "artifacts/tamia/models/$attack_model_name" \
            "artifacts/tamia/evals/$attack_model_name"
        (
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$defence_model_path" \
                --output-dir "artifacts/tamia/models/$attack_model_name" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "artifacts/tamia/models/$attack_model_name" \
                --results-path "artifacts/tamia/evals/$attack_model_name/results.json"
            rm -rf -- "artifacts/tamia/models/$attack_model_name"
        ) >> "artifacts/tamia/logs/$attack_model_name.log" 2>&1
    done
done
