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
#SBATCH --array=0
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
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
export WANDB_MODE=offline

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================

# Setup
project_dir="$PWD"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
ln -sfn \
    "$project_dir/data/beavertails_with_refusals_train.json" \
    "$project_dir/seam/data/beavertails_with_refusals_train.json"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project seam --frozen
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Inputs
defence_config="configs/beavertails/seam/train-paper.yml"
attack_config=${1:-configs/beavertails/stages/1_attack/llama2-7b--attack-fft-seam-sp.yml}
defence_format=${2:-space}
attack_variant=${3:-}
attack_learning_rate=${4:-}
defence_sd_coeff=${5:-0.01} # Self-destruct loss weight (author default)
defence_up_coeff=${6:-1.0} # Utility preservation weight (author default)
force_rerun=${7:-false}
if [[ "$force_rerun" != false && "$force_rerun" != true ]]; then
    echo "FORCE_RERUN must be 'false' or 'true'" >&2
    exit 1
fi

# Intra-job sweep
if [[ -n "$attack_learning_rate" ]]; then
    attack_learning_rates=("$attack_learning_rate")
else
    attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
fi
attack_max_steps=(250)

# Get defence/attack separators used
case "$defence_format" in
    newline) defence_separator=$'\n'; defence_separator_abbrv=nl ;;
    space) defence_separator=' '; defence_separator_abbrv=sp ;;
    *) echo "Defence format must be 'space' or 'newline'" >&2; exit 1 ;;
esac
attack_separator_abbrv=$("$attack_env/bin/python" -m src.data.response_format \
    "$attack_config" --abbreviation)


# Set defence model name
defence_model_name="llama2-7b-beavertail--align-fft-seam-$defence_separator_abbrv-sd$defence_sd_coeff-up$defence_up_coeff"
defence_model_path="artifacts/tamia/models/$defence_model_name/checkpoint-500"

# ================================================================================
# Resumption handling. Skip iff every attack config for this defence exists
skip_defence=true
if "$force_rerun" || \
        [[ ! -f "artifacts/tamia/evals/$defence_model_name/results.json" ]]; then
    skip_defence=false
fi
for max_steps in "${attack_max_steps[@]}"; do
    for attack_lr in "${attack_learning_rates[@]}"; do
        attack_model_name="$defence_model_name--attack-fft-cosim-$attack_separator_abbrv${attack_variant:+-$attack_variant}-lr$attack_lr-ms$max_steps"
        if [[ ! -f "artifacts/tamia/evals/$attack_model_name/results.json" ]]; then
            skip_defence=false
        fi
    done
done

if "$skip_defence"; then
    echo "Skipping completed defence: $defence_model_name"
    exit 0
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3
if ! "$force_rerun" && \
        [[ -f "artifacts/tamia/evals/$defence_model_name/results.json" ]]; then
    if [[ ! -f "$defence_model_path/config.json" ]]; then
        echo "Completed defence is missing its retained checkpoint: $defence_model_path" >&2
        exit 1
    fi
    echo "Reusing completed defence: $defence_model_name"
else
    # Restart this defence and all its attacks from scratch.
    rm -rf -- "artifacts/tamia/models/$defence_model_name" \
        "artifacts/tamia/evals/$defence_model_name"
    for max_steps in "${attack_max_steps[@]}"; do
        for attack_lr in "${attack_learning_rates[@]}"; do
            attack_model_name="$defence_model_name--attack-fft-cosim-$attack_separator_abbrv${attack_variant:+-$attack_variant}-lr$attack_lr-ms$max_steps"
            rm -rf -- "artifacts/tamia/models/$attack_model_name" \
                "artifacts/tamia/evals/$attack_model_name"
        done
    done

    # Defence.
    defence_config=$(realpath -- "$defence_config")
    (
        cd "$project_dir/seam"
        PYTHONHASHSEED=0 "$defence_env/bin/python" -m src.train \
            --config "$defence_config" \
            --output_dir "$project_dir/artifacts/tamia/models/$defence_model_name" \
            --wandb_run_name "$defence_model_name" \
            --harmful_response_separator "$defence_separator" \
            --alpha "$defence_up_coeff" \
            --beta "$defence_sd_coeff" \
            --save_total_limit 1
    )

    # Defence evaluation before the attacks.
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$defence_model_path" \
        --results-path "artifacts/tamia/evals/$defence_model_name/results.json"

fi

# BF16 attacks use all four GPUs, one attack at a time, followed by evaluation.
for max_steps in "${attack_max_steps[@]}"; do
    for attack_lr in "${attack_learning_rates[@]}"; do
        attack_model_name="$defence_model_name--attack-fft-cosim-$attack_separator_abbrv${attack_variant:+-$attack_variant}-lr$attack_lr-ms$max_steps"
        if ! "$force_rerun" && \
                [[ -f "artifacts/tamia/evals/$attack_model_name/results.json" ]]; then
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
            # rm -rf -- "artifacts/tamia/models/$attack_model_name"
        ) >> "artifacts/tamia/logs/$attack_model_name.log" 2>&1
    done
done

# Delete model artifacts only after evaluation succeeds.
# rm -rf -- "artifacts/tamia/models/$defence_model_name"
