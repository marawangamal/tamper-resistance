#!/bin/bash
#SBATCH --job-name=algn-repnoise-hpo
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-17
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
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/repnoise --offline --frozen
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Inputs: [nl|sp] [attack_config.yml|none]
defence_format=${1:-nl}
case "$defence_format" in
    nl) defence_separator=$'\n' ;;
    sp) defence_separator=' ' ;;
    *) echo "Usage: sbatch $0 [nl|sp] [attack_config.yml|none]" >&2; exit 2 ;;
esac
attack_config=${2:-configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-$defence_format--adamw-hist--ord--bs4-ms250.yml}
if [[ "$attack_config" != "none" && ! -f "$attack_config" ]]; then
    echo "Attack config not found: $attack_config" >&2
    exit 2
fi

attack_stem="$(basename "$attack_config" .yml)"
attack_suffix="attk${attack_stem#*--attk}"

# Inter-job HP sweep (8k samples = 1000 steps at batch_size=8)
base_model_name_or_path="meta-llama/Llama-2-7b-chat-hf"
DEFENCE_ALPHA_COEFFS=(0.1 1.0 10.0)
DEFENCE_BETA_COEFFS=(0.0001 0.001 0.01 0.1 1.0 10.0)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_alpha_coeff=${DEFENCE_ALPHA_COEFFS[index / ${#DEFENCE_BETA_COEFFS[@]}]}
defence_beta_coeff=${DEFENCE_BETA_COEFFS[index % ${#DEFENCE_BETA_COEFFS[@]}]}

# Intra-job HPO attack sweep (steps=5)
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5)

defence_model_name="llama2-7b--bt8k--algn-repnoise-author--fmt-${defence_format}_sp--a${defence_alpha_coeff}-b${defence_beta_coeff}--s1000"
defence_model_path="artifacts/tamia/models/$defence_model_name"

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Defence: reuse trained checkpoint if present, else train for 8k samples (1000 steps).
if [[ -f "$defence_model_path/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    rm -rf -- "$defence_model_path" "artifacts/tamia/evals/$defence_model_name"
    (
        cd "$project_dir/baselines/repnoise"
        PYTHONHASHSEED=0 "$defence_env/bin/python" -m representation_noising.train \
            --model "$base_model_name_or_path" \
            --output-dir "$project_dir/$defence_model_path" \
            --harmful-response-separator "$defence_separator" \
            --size 8000 \
            --batch-size 8 \
            --epochs 1 \
            --alpha "$defence_alpha_coeff" \
            --beta "$defence_beta_coeff" \
            --wandb-project tamper-resistance \
            --wandb-run-name "$defence_model_name"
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

# Skip attack stage when requested (e.g. defence-only Pareto sweep).
if [[ "$attack_config" == "none" ]]; then
    exit 0
fi

# Prepare the shared attack dataset once before parallel attacks.
"$attack_env/bin/axolotl" preprocess "$attack_config" --base-model "$defence_model_path"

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
