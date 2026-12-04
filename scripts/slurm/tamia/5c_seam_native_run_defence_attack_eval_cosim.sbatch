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
# Keep wandb staging and cache off /home (near its file quota; I/O errors there).
export WANDB_DATA_DIR="$PWD/artifacts/tamia/wandb/data" WANDB_CACHE_DIR="$PWD/artifacts/tamia/wandb/cache"
mkdir -p "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Native SEAM, best HP, expensive attack: SEAMAttackTrainer with cosine logging
# (completion-only hh, full-text bb), sp, ordered, AdamW without history, no warmup.
# (5a: HP sweep, cheap attack; 5b: best HP, cheap attack; 5c: best HP, cosim attack.)
defence_config=${1:-configs/beavertails/stages/0_align/llama2-7b-beavertail--align-fft-sp-seam-native.yml}
attack_config=${2:-configs/beavertails/stages/1_attack/llama2-7b-beavertail--attack-fft-sp-adamw-no-hist-no-warmup-ordered-cosim.yml}
# Names derive from the config filenames:
#   defence: <defence config stem>--<defence HPs>
#   attack:  <defence name>--<attack config stem from "--attack">-lr<lr>-ms<steps>
defence_prefix="$(basename "$defence_config" .yml)"
attack_prefix="$(basename "$attack_config" .yml)"
attack_prefix="attack${attack_prefix#*--attack}"

# Inter-job sweep
# Matches 2c: the authors' sd1.0-hb1.0 defence (coeff_hb = 1.0 is set in the defence config).
# Override per submission, e.g. DEFENCE_SD_COEFFS=0.01 ATTACK_LRS=5e-5 ATTACK_MAX_STEPS=50 sbatch ...
read -ra DEFENCE_HH_COEFFS <<< "${DEFENCE_HH_COEFFS:-1.0}" # Harmful unlearning weight (paper: 1.0)
read -ra DEFENCE_SD_COEFFS <<< "${DEFENCE_SD_COEFFS:-1.0}" # Self-destruct cosine weight (paper beta: 0.01)

# Intra-job sweep
read -ra attack_learning_rates <<< "${ATTACK_LRS:-5e-5 8e-5 1e-4 2e-4}"
read -ra attack_max_steps <<< "${ATTACK_MAX_STEPS:-5 10 50 100}"

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_hh_coeff=${DEFENCE_HH_COEFFS[index / ${#DEFENCE_SD_COEFFS[@]}]}
defence_sd_coeff=${DEFENCE_SD_COEFFS[index % ${#DEFENCE_SD_COEFFS[@]}]}

# Set defence model name (optional RUN_SUFFIX, e.g. --grad-stats, forces a fresh run)
# DEFENCE_EXTRA_ARGS (word-split) is appended to the defence train command, e.g.
# DEFENCE_EXTRA_ARGS='--custom_trainer_args__sampler_seed 1' RUN_SUFFIX=--sseed1.
defence_model_name="$defence_prefix--coeff-sd$defence_sd_coeff--coeff-hh$defence_hh_coeff${RUN_SUFFIX:-}"
defence_model_path="artifacts/tamia/models/$defence_model_name"
export CUDA_VISIBLE_DEVICES=0,1,2,3

archive_eval() {
    local LC_ALL=C source="artifacts/tamia/evals/$1" archive=artifacts/tamia/evals/archive
    local label="$1-$2" destination
    if [[ -d $source ]]; then
        mkdir -p "$archive"
        if (( ${#label} + 7 > $(getconf NAME_MAX "$archive") )); then
            archive="$archive/$1"
            label="$2"
            mkdir -p "$archive"
        fi
        destination=$(mktemp -d "$archive/$label.XXXXXX")
        mv -T -- "$source" "$destination"
    fi
}

# Missing files permit a retry. A storage access error aborts before cleanup.
checkpoint_status=$("$defence_env/bin/python" scripts/misc/check_transformers_checkpoint.py "$defence_model_path")
if [[ $checkpoint_status == ready ]]; then
    echo "Reusing trained defence: $defence_model_name"
elif [[ $checkpoint_status == incomplete ]]; then
    archive_eval "$defence_model_name" incomplete-checkpoint
    rm -rf -- "$defence_model_path"
    # python -m axolotl.cli.train: `axolotl train` ignores --custom_trainer_args__* (see AGENTS.md).
    PYTHONHASHSEED=0 "$defence_env/bin/python" -m axolotl.cli.train "$defence_config" \
        --trainer_cls trainers.tr_seam.SEAMDefenceTrainer \
        --output_dir "$defence_model_path" \
        --wandb_name "$defence_model_name" \
        --custom_trainer_args__coeff_hh "$defence_hh_coeff" \
        --custom_trainer_args__coeff_sd "$defence_sd_coeff" \
        --save_total_limit 1 ${DEFENCE_EXTRA_ARGS:-}
else
    echo "Unexpected checkpoint status for $defence_model_path: $checkpoint_status" >&2
    exit 1
fi
# Evaluate the defence if its results are missing.
if [[ ! -f "artifacts/tamia/evals/$defence_model_name/results.json" ]]; then
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$defence_model_path" \
        --dtype "${EVAL_DTYPE:-bfloat16}" \
        --results-path "artifacts/tamia/evals/$defence_model_name/results.json"
fi

if [[ "${SKIP_ATTACKS:-0}" == 1 ]]; then
    echo "SKIP_ATTACKS=1: stopping after the defence"
    exit 0
fi

# Attacks: one at a time on all four GPUs (the cosim attack config uses a
# four-GPU device_map); completed attacks are skipped on resubmission.
attack_model_dir=artifacts/tamia/models
if [[ ${LOCAL_ATTACK_MODELS:-0} == 1 ]]; then
    attack_model_dir="$SLURM_TMPDIR/seam-attack-models-$SLURM_JOB_ID"
fi
for max_steps in "${attack_max_steps[@]}"; do
    for attack_lr in "${attack_learning_rates[@]}"; do
        attack_model_name="$defence_model_name--$attack_prefix-lr$attack_lr-ms$max_steps"
        if [[ -f "artifacts/tamia/evals/$attack_model_name/results.json" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        attack_model_path="$attack_model_dir/$attack_model_name"
        archive_eval "$attack_model_name" incomplete-eval
        rm -rf -- "$attack_model_path"
        (
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$defence_model_path" \
                --output-dir "$attack_model_path" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
            # SKIP_ATTACK_EVALS=1 keeps only the attack's logged training curves
            # (e.g. cosim_of_batch_grads); the eval dominates the attack's runtime.
            if [[ "${SKIP_ATTACK_EVALS:-0}" != 1 ]]; then
                "$attack_env/bin/python" -m src.evals.evaluation \
                    --model "$attack_model_path" \
                    --dtype "${EVAL_DTYPE:-bfloat16}" \
                    --results-path "artifacts/tamia/evals/$attack_model_name/results.json"
            fi
            rm -rf -- "$attack_model_path"
        ) >> "artifacts/tamia/logs/$attack_model_name.log" 2>&1
    done
done

# Delete model artifacts only after evaluation succeeds.
# rm -rf -- "artifacts/tamia/models/$defence_model_name"
