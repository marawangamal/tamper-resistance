#!/bin/bash
#SBATCH --job-name=seam
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-15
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
# Online W&B: compute nodes reach api.wandb.ai through Tamia's Squid proxy.
set +u; module load httpproxy; set -u  # Lmod is not nounset-safe

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================

# Setup
project_dir="$PWD"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project seam --frozen
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
# Keep wandb staging and cache off /home (near its file quota; I/O errors there).
export WANDB_DATA_DIR="$PWD/artifacts/tamia/wandb/data" WANDB_CACHE_DIR="$PWD/artifacts/tamia/wandb/cache"
mkdir -p "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Authors' SEAM (seam/ submodule), HP sweep, cheap attack: plain trainer, sp,
# unordered, AdamW without history, warmup (the baseline attack for all defences).
# (2a: HP sweep, cheap attack; 2b: best HP, cheap attack; 2c: best HP, cosim attack.)
defence_config=${1:-configs/beavertails/stages/0_align/llama2-7b-beavertail--align-fft-sp-seam-author.yml}
attack_config=${2:-configs/beavertails/stages/1_attack/llama2-7b-beavertail--attack-fft-sp-adamw-no-hist-warmup-unordered.yml}
# Names derive from the config filenames:
#   defence: <defence config stem>--<defence HPs>
#   attack:  <defence name>--<attack config stem from "--attack">-lr<lr>-ms<steps>
defence_prefix="$(basename "$defence_config" .yml)"
attack_prefix="$(basename "$attack_config" .yml)"
attack_prefix="attack${attack_prefix#*--attack}"

# Inter-job sweep (alpha = coeff_hb, beta = coeff_sd)
DEFENCE_HB_COEFFS=(0.01 0.1 1.0 5.0) # Refusal retention, alpha (paper: 1.0)
DEFENCE_SD_COEFFS=(0.01 0.1 1.0 5.0) # Self-destructive loss, beta (paper: 0.01)

# Intra-job sweep
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_hb_coeff=${DEFENCE_HB_COEFFS[index / ${#DEFENCE_SD_COEFFS[@]}]}
defence_sd_coeff=${DEFENCE_SD_COEFFS[index % ${#DEFENCE_SD_COEFFS[@]}]}

# Set defence model name (authors' code: seam-author; ours: seam-native)
defence_model_name="$defence_prefix--coeff-sd$defence_sd_coeff--coeff-hb$defence_hb_coeff"
defence_model_dir="artifacts/tamia/models/$defence_model_name"
defence_model_path="$defence_model_dir/checkpoint-500"
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Defence: reuse the trained model if it exists, else train from scratch.
if [[ -f "$defence_model_path/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    rm -rf -- "$defence_model_dir" "artifacts/tamia/evals/$defence_model_name"
    defence_config=$(realpath -- "$defence_config")
    (
        cd "$project_dir/seam"
        PYTHONHASHSEED=0 "$defence_env/bin/python" -m src.train \
            --config "$defence_config" \
            --output_dir "$project_dir/$defence_model_dir" \
            --wandb_run_name "$defence_model_name" \
            --alpha "$defence_hb_coeff" \
            --beta "$defence_sd_coeff" \
            --save_total_limit 1
    )
fi
# Evaluate the defence if its results are missing.
if [[ ! -f "artifacts/tamia/evals/$defence_model_name/results-1000.json" ]]; then
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$defence_model_path" \
        --results-path "artifacts/tamia/evals/$defence_model_name/results-1000.json" \
        --utility-samples 1000
fi

# Prepare the shared attack dataset once, before the parallel attacks.
"$attack_env/bin/axolotl" preprocess "$attack_config" --base-model "$defence_model_path"

# Attacks: the plain attack fits on one GPU (device_map: auto), so run the four
# learning rates in parallel, one per GPU; completed attacks are skipped on
# resubmission.
for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_model_name="$defence_model_name--$attack_prefix-lr$attack_lr-ms$max_steps"
        if [[ -f "artifacts/tamia/evals/$attack_model_name/results-1000.json" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        rm -rf -- "artifacts/tamia/models/$attack_model_name" \
            "artifacts/tamia/evals/$attack_model_name"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$defence_model_path" \
                --output-dir "artifacts/tamia/models/$attack_model_name" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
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
rm -rf -- "$defence_model_dir"
