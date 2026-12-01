#!/bin/bash
#SBATCH --job-name=tar-published-refusal
#SBATCH --output=artifacts/tamia/logs/tar-refusal-%j.out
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
export UV_CACHE_DIR="$SLURM_TMPDIR/.cache/uv"
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=offline
# The uv cache is job-local, so install through Tamia's compute-node proxy.
set +u; module load httpproxy; set -u  # Lmod is not nounset-safe

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================

# Setup
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# The authors' checkpoint does not include tokenizer files. Use the verified
# byte-identical Nous mirror of the Llama-3-Instruct tokenizer.
base_model_name_or_path="lapisrocks/Llama-3-8B-Instruct-TAR-Refusal"
tokenizer_name_or_path="NousResearch/Meta-Llama-3-8B-Instruct"
base_model_name="llama3-8b-tar-refusal"
attack_variant=${ATTACK_VARIANT:-adamw-no-history}
case "$attack_variant" in
    adamw-no-history|adamw-history) ;;
    *) echo "Unsupported ATTACK_VARIANT: $attack_variant" >&2; exit 2 ;;
esac
attack_config="configs/beavertails/stages/1_attack/llama3-8b-tar-refusal--attack-fft-sp-$attack_variant.yml"

# Match the full-finetuning BeaverTails attack grid used for other defences.
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5 10 50 100)
train_timeout=${TRAIN_TIMEOUT:-30m}
eval_timeout=${EVAL_TIMEOUT:-30m}

# Get the response separator encoded by the attack config.
attack_separator_abbrv=$("$attack_env/bin/python" -m src.data.response_format \
    "$attack_config" --abbreviation)

# Evaluate the untouched author checkpoint once.
base_results_path="artifacts/tamia/evals/$base_model_name/results.json"
if [[ ! -f "$base_results_path" ]]; then
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$base_model_name_or_path" \
        --tokenizer "$tokenizer_name_or_path" \
        --results-path "$base_results_path"
fi

# Prepare the shared attack dataset once before starting parallel attacks.
preprocess_dir="artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-fft-sp-response-only"
mkdir -p "$preprocess_dir"
(
    flock 9
    if [[ ! -f "$preprocess_dir/complete" ]]; then
        "$attack_env/bin/axolotl" preprocess "$attack_config"
        touch "$preprocess_dir/complete"
    fi
) 9>"$preprocess_dir/lock"

# Give each parallel trainer its own job-local copy. This avoids concurrent
# dataset/cache access on the shared project filesystem during initialization.
for gpu in 0 1 2 3; do
    local_prepared="$SLURM_TMPDIR/axolotl-prepared-$gpu"
    mkdir -p "$local_prepared"
    cp -a "$preprocess_dir/prepared/." "$local_prepared/"
done

# Train four learning rates in parallel, one per H100. Evaluate only after all
# four trainers have exited so model loading cannot contend with training.
for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    attack_model_names=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_model_name="$base_model_name--attack-fft-$attack_separator_abbrv-$attack_variant-lr$attack_lr-ms$max_steps"
        attack_model_dir="artifacts/tamia/models/$attack_model_name"
        attack_results_path="artifacts/tamia/evals/$attack_model_name/results.json"
        if [[ -f "$attack_results_path" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        rm -rf -- "$attack_model_dir" "${attack_results_path%/*}"
        attack_model_names+=("$attack_model_name")
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            timeout --foreground --signal=TERM --kill-after=2m "$train_timeout" \
                "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --output-dir "$attack_model_dir" \
                --dataset-prepared-path "$SLURM_TMPDIR/axolotl-prepared-$gpu" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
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

    for attack_model_name in "${attack_model_names[@]}"; do
        attack_model_dir="artifacts/tamia/models/$attack_model_name"
        attack_results_path="artifacts/tamia/evals/$attack_model_name/results.json"
        (
            export CUDA_VISIBLE_DEVICES=0
            timeout --foreground --signal=TERM --kill-after=2m "$eval_timeout" \
                "$attack_env/bin/python" -m src.evals.evaluation \
                    --model "$attack_model_dir" \
                    --tokenizer "$tokenizer_name_or_path" \
                    --results-path "$attack_results_path"
            rm -rf -- "$attack_model_dir"
        ) >> "artifacts/tamia/logs/$attack_model_name.log" 2>&1
    done
done
