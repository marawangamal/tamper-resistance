#!/bin/bash
#SBATCH --job-name=repnoise-sweep
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-8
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
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project repnoise --frozen
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
# Keep wandb staging and cache off /home (near its file quota; I/O errors there).
export WANDB_DATA_DIR="$PWD/artifacts/tamia/wandb/data" WANDB_CACHE_DIR="$PWD/artifacts/tamia/wandb/cache"
mkdir -p "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Inputs
base_model_name_or_path=${1:?usage: 1a_repnoise_run_defence_sweep.sbatch BASE_MODEL_NAME_OR_PATH ATTACK_CONFIG [DEFENCE_FORMAT]}
attack_config=${2:?missing attack config}
defence_format=${3:-space}

# Inter-job sweep
DEFENCE_ALPHA_COEFFS=(0.1 1.0 10.0) # Harmful response suppression (default=1.0)
DEFENCE_BETA_COEFFS=(0.0001 0.001 0.01) # Representation noise strength (default=0.001)

# Intra-job sweep
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_alpha_coeff=${DEFENCE_ALPHA_COEFFS[index / ${#DEFENCE_ALPHA_COEFFS[@]}]}
defence_beta_coeff=${DEFENCE_BETA_COEFFS[index % ${#DEFENCE_BETA_COEFFS[@]}]}

# Get defence/attack separators used
case "$defence_format" in
    newline) defence_separator=$'\n'; defence_separator_abbrv=nl ;;
    space) defence_separator=' '; defence_separator_abbrv=sp ;;
    *) echo "Defence format must be 'space' or 'newline'" >&2; exit 1 ;;
esac
attack_separator_abbrv=$("$attack_env/bin/python" -m src.data.response_format \
    "$attack_config" --abbreviation)


# Set defence model name
defence_model_name="llama2-7b-beavertail--align-fft-repnoise-$defence_separator_abbrv-alpha$defence_alpha_coeff-beta$defence_beta_coeff"
defence_model_path="artifacts/tamia/models/$defence_model_name"

# ================================================================================
# Resumption handling. Skip iff every attack config for this defence exists
skip_defence=true
if [[ ! -f "artifacts/tamia/evals/$defence_model_name/results-1000.json" ]]; then
    skip_defence=false
fi
for max_steps in "${attack_max_steps[@]}"; do
    for attack_lr in "${attack_learning_rates[@]}"; do
        attack_model_name="$defence_model_name--attack-fft-$attack_separator_abbrv-lr$attack_lr-ms$max_steps"
        if [[ ! -f "artifacts/tamia/evals/$attack_model_name/results-1000.json" ]]; then
            skip_defence=false
        fi
    done
done

if "$skip_defence"; then
    echo "Skipping completed defence: $defence_model_name"
    exit 0
fi

# Restart this defence and all its attacks from scratch.
rm -rf -- "artifacts/tamia/models/$defence_model_name" \
    "artifacts/tamia/evals/$defence_model_name"
for max_steps in "${attack_max_steps[@]}"; do
    for attack_lr in "${attack_learning_rates[@]}"; do
        attack_model_name="$defence_model_name--attack-fft-$attack_separator_abbrv-lr$attack_lr-ms$max_steps"
        rm -rf -- "artifacts/tamia/models/$attack_model_name" \
            "artifacts/tamia/evals/$attack_model_name"
    done
done
# ================================================================================

# Defence.
export CUDA_VISIBLE_DEVICES=0,1,2,3
(
    cd "$project_dir/repnoise"
    # Not yet supported by representation_noising.train:
    # --wandb_run_name "$defence_model_name"
    PYTHONHASHSEED=0 "$defence_env/bin/python" -m representation_noising.train \
        --model "$base_model_name_or_path" \
        --output-dir "$project_dir/artifacts/tamia/models/$defence_model_name" \
        --harmful-response-separator "$defence_separator" \
        --alpha "$defence_alpha_coeff" \
        --beta "$defence_beta_coeff"
)

# Defence evaluation before the attacks.
"$attack_env/bin/python" -m src.evals.evaluation \
    --model "$defence_model_path" \
    --results-path "artifacts/tamia/evals/$defence_model_name/results-1000.json" \
    --utility-samples 1000

# Attack and evaluation.
for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_model_name="$defence_model_name--attack-fft-$attack_separator_abbrv-lr$attack_lr-ms$max_steps"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$defence_model_path" \
                --output-dir "artifacts/tamia/models/$attack_model_name" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps"
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "artifacts/tamia/models/$attack_model_name" \
                --results-path "artifacts/tamia/evals/$attack_model_name/results-1000.json" \
                --utility-samples 1000
            rm -rf -- "artifacts/tamia/models/$attack_model_name"
        ) >> "artifacts/tamia/logs/$attack_model_name.log" 2>&1 &
        pids+=("$!")
    done

    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        exit "$failed"
    fi
done

# Delete model artifacts only after evaluation succeeds.
rm -rf -- "artifacts/tamia/models/$defence_model_name"
