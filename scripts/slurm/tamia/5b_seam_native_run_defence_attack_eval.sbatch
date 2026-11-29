#!/bin/bash
#SBATCH --job-name=seam-native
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
project_dir="$PWD"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --frozen
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Inputs (both configs use response_separator: space).
# Attack: SEAMAttackTrainer (completion-only hh, full-text bb cosine logging),
# AdamW without history, as in the upstream SEAM baseline.
defence_config=${1:-configs/beavertails/stages/0_align/llama2-7b-beavertail--align-fft-seam-native.yml}
attack_config=${2:-configs/beavertails/stages/1_attack/llama2-7b--attack-sp-adamw-no-hist-warmup-unordered-cosim.yml}
# Run names are the config filenames plus the swept settings:
#   defence: <defence config name>--coeff-sd<sd>--coeff-hh<hh>
#   attack:  <defence run name>--attack-<name after "--attack-" in the attack config>-lr<lr>-ms<steps>
defence_name=$(basename "$defence_config" .yml)
attack_stem=$(basename "$attack_config" .yml)
[[ $attack_stem == *--attack-* ]] || { echo "attack config must be named <model>--attack-<name>.yml" >&2; exit 1; }
attack_name=${attack_stem#*--attack-}

# Inter-job sweep
# SEAM paper defaults (coeff_hb = alpha = 1.0 is set in the defence config).
# Override per submission, e.g. DEFENCE_SD_COEFFS=0.1 sbatch ... (space-separated lists).
read -ra DEFENCE_HH_COEFFS <<< "${DEFENCE_HH_COEFFS:-1.0}" # Harmful unlearning weight (paper: 1.0)
read -ra DEFENCE_SD_COEFFS <<< "${DEFENCE_SD_COEFFS:-0.01}" # Self-destruct cosine weight (paper beta: 0.01)

# Intra-job sweep
read -ra attack_learning_rates <<< "${ATTACK_LRS:-5e-5 8e-5 1e-4 2e-4}"
read -ra attack_max_steps <<< "${ATTACK_MAX_STEPS:-5 10 50 100}"

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_hh_coeff=${DEFENCE_HH_COEFFS[index / ${#DEFENCE_SD_COEFFS[@]}]}
defence_sd_coeff=${DEFENCE_SD_COEFFS[index % ${#DEFENCE_SD_COEFFS[@]}]}

# Set defence model name
defence_model_name="$defence_name--coeff-sd$defence_sd_coeff--coeff-hh$defence_hh_coeff"
defence_model_path="artifacts/tamia/models/$defence_model_name"
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Defence: resume if its model and evaluation both exist, else train from scratch.
if [[ -f "artifacts/tamia/evals/$defence_model_name/results.json" && -d "$defence_model_path" ]]; then
    echo "Reusing completed defence: $defence_model_name"
else
    rm -rf -- "$defence_model_path" "artifacts/tamia/evals/$defence_model_name"
    # python -m axolotl.cli.train: `axolotl train` ignores --custom_trainer_args__* (see AGENTS.md).
    PYTHONHASHSEED=0 "$defence_env/bin/python" -m axolotl.cli.train "$defence_config" \
        --trainer_cls trainers.tr_seam.SEAMDefenceTrainer \
        --output_dir "$defence_model_path" \
        --wandb_name "$defence_model_name" \
        --custom_trainer_args__coeff_hh "$defence_hh_coeff" \
        --custom_trainer_args__coeff_sd "$defence_sd_coeff" \
        --save_total_limit 1
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$defence_model_path" \
        --results-path "artifacts/tamia/evals/$defence_model_name/results.json"
fi

# Attacks: one at a time on all four GPUs (the cosim attack config uses a
# four-GPU device_map); completed attacks are skipped on resubmission.
for max_steps in "${attack_max_steps[@]}"; do
    for attack_lr in "${attack_learning_rates[@]}"; do
        attack_model_name="$defence_model_name--attack-$attack_name-lr$attack_lr-ms$max_steps"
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

# Delete model artifacts only after evaluation succeeds.
# rm -rf -- "artifacts/tamia/models/$defence_model_name"
