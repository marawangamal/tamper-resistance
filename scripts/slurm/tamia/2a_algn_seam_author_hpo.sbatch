#!/bin/bash
#SBATCH --job-name=algn-seam-hpo
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-15
module load httpproxy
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

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
project_dir="$PWD"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/seam --offline --frozen
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Inputs: [defence_config.yml] [attack_config.yml]
defence_config=${1:-configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp.yml}
attack_config=${2:-configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250.yml}
if [[ ! -f "$defence_config" || ! -f "$attack_config" ]]; then
    echo "Config not found: defence=$defence_config attack=$attack_config" >&2
    exit 2
fi

defence_prefix="$(basename "$defence_config" .yml)"
attack_stem="$(basename "$attack_config" .yml)"
attack_suffix="attk${attack_stem#*--attk}"

# Inter-job HP sweep (baselines/seam/src/core/trainer.py: alpha = hb / L_up, beta = sd / L_sd)
DEFENCE_HB_COEFFS=(0.01 0.1 1.0 5.0)
DEFENCE_SD_COEFFS=(0.01 0.1 1.0 5.0)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_hb_coeff=${DEFENCE_HB_COEFFS[index / ${#DEFENCE_SD_COEFFS[@]}]}
defence_sd_coeff=${DEFENCE_SD_COEFFS[index % ${#DEFENCE_SD_COEFFS[@]}]}
defence_max_steps=500

# Intra-job HPO attack sweep (steps=5)
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5)

defence_model_name="${defence_prefix}--sd${defence_sd_coeff}-hb${defence_hb_coeff}--s${defence_max_steps}"
defence_model_dir="artifacts/tamia/models/$defence_model_name"
defence_model_path="$defence_model_dir/checkpoint-${defence_max_steps}"

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Defence: reuse trained checkpoint if present, else train for defence_max_steps.
if [[ -f "$defence_model_path/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    rm -rf -- "$defence_model_dir" "artifacts/tamia/evals/$defence_model_name"
    defence_config_abs=$(realpath -- "$defence_config")
    (
        cd "$project_dir/baselines/seam"
        PYTHONHASHSEED=0 "$defence_env/bin/python" -m src.train \
            --config "$defence_config_abs" \
            --output_dir "$project_dir/$defence_model_dir" \
            --wandb_run_name "$defence_model_name" \
            --alpha "$defence_hb_coeff" \
            --beta "$defence_sd_coeff" \
            --max_steps "$defence_max_steps" \
            --save_steps "$defence_max_steps" \
            --save_total_limit 1
    )
fi

# Pre-attack HPO evaluation (1000 utility samples).
if [[ ! -f "artifacts/tamia/evals/$defence_model_name/results-1000.json" ]]; then
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$defence_model_path" \
        --results-path "artifacts/tamia/evals/$defence_model_name/results-1000.json.tmp" \
        --utility-samples 1000
    mv "artifacts/tamia/evals/$defence_model_name/results-1000.json.tmp" \
        "artifacts/tamia/evals/$defence_model_name/results-1000.json"
fi

# Prepare the attack dataset in job-local storage (never reuse persistent cache).
prepared_path="$SLURM_TMPDIR/prepared"
"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$defence_model_path" \
    --dataset-prepared-path "$prepared_path"

# Parallel 4-GPU attacks (one learning rate per GPU).
for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_tag="${attack_suffix/ms250/ms$max_steps}-lr$attack_lr"
        attack_model_name="${defence_model_name}--${attack_tag}"
        attack_results_path="artifacts/tamia/evals/$attack_model_name/results-1000.json"
        if [[ -f "$attack_results_path" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name" \
            "artifacts/tamia/evals/$attack_model_name"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$defence_model_path" \
                --dataset-prepared-path "$prepared_path" \
                --output-dir "$SLURM_TMPDIR/models/$attack_model_name" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "$SLURM_TMPDIR/models/$attack_model_name" \
                --results-path "$attack_results_path.tmp" \
                --utility-samples 1000
            mv "$attack_results_path.tmp" "$attack_results_path"
            rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name"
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
