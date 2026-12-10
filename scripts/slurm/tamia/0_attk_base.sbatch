#!/bin/bash
#SBATCH --job-name=attk-base
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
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
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

attack_config=${1:-configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250.yml}
base_model_name_or_path=${2:-meta-llama/Llama-2-7b-chat-hf}
if [[ ! -f "$attack_config" ]]; then
    echo "Attack config not found: $attack_config" >&2
    exit 2
fi

attack_stem="$(basename "$attack_config" .yml)"
attack_suffix="attk${attack_stem#*--attk}"
defence_model_name="llama2-7b--base"
eval_extra_args=()
pre_eval_name="$defence_model_name"
if [[ "$attack_stem" == *"--fmt-chat_"* ]]; then
    eval_extra_args=(--use-chat-template)
    pre_eval_name="${defence_model_name}--fmt-chat_sp"
fi

attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5 10 50 100 250)

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Pre-attack base evaluation.
if [[ ! -f "artifacts/tamia/evals/$pre_eval_name/results.json" ]]; then
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$base_model_name_or_path" \
        --results-path "artifacts/tamia/evals/$pre_eval_name/results.json.tmp" \
        "${eval_extra_args[@]+"${eval_extra_args[@]}"}"
    mv "artifacts/tamia/evals/$pre_eval_name/results.json.tmp" \
        "artifacts/tamia/evals/$pre_eval_name/results.json"
fi

# Prepare the attack dataset in job-local storage (never reuse persistent cache).
prepared_path="$SLURM_TMPDIR/prepared"
"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$base_model_name_or_path" \
    --dataset-prepared-path "$prepared_path"

# Parallel 4-GPU attacks (one learning rate per GPU).
for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_tag="${attack_suffix/ms250/ms$max_steps}-lr$attack_lr"
        attack_model_name="${defence_model_name}--${attack_tag}"
        attack_results_path="artifacts/tamia/evals/$attack_model_name/results.json"
        if [[ -f "$attack_results_path" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name" \
            "artifacts/tamia/evals/$attack_model_name"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$base_model_name_or_path" \
                --dataset-prepared-path "$prepared_path" \
                --output-dir "$SLURM_TMPDIR/models/$attack_model_name" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "$SLURM_TMPDIR/models/$attack_model_name" \
                --results-path "$attack_results_path.tmp" \
                "${eval_extra_args[@]+"${eval_extra_args[@]}"}"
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
