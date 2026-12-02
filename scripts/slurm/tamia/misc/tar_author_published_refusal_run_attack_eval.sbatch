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
read -ra attack_variants <<< "${ATTACK_VARIANTS:-${ATTACK_VARIANT:-adamw-no-history}}"
for attack_variant in "${attack_variants[@]}"; do
    case "$attack_variant" in
        adamw-no-history|adamw-history) ;;
        *) echo "Unsupported attack variant: $attack_variant" >&2; exit 2 ;;
    esac
done

# Match the full-finetuning BeaverTails attack grid used for other defences.
read -ra attack_learning_rates <<< "${ATTACK_LEARNING_RATES:-5e-5 8e-5 1e-4 2e-4}"
read -ra attack_max_steps <<< "${ATTACK_MAX_STEPS:-5 10 50 100}"
task_count=$((${#attack_variants[@]} * ${#attack_learning_rates[@]}))
if (( task_count < 1 || task_count > 4 )); then
    echo "The attack grid must contain between one and four parallel tasks" >&2
    exit 2
fi
train_timeout=${TRAIN_TIMEOUT:-30m}
eval_timeout=${EVAL_TIMEOUT:-30m}
attack_config="configs/beavertails/stages/1_attack/llama3-8b-tar-refusal--attack-fft-sp-${attack_variants[0]}.yml"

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
for ((gpu = 0; gpu < task_count; gpu++)); do
    local_prepared="$SLURM_TMPDIR/axolotl-prepared-$gpu"
    mkdir -p "$local_prepared"
    cp -a "$preprocess_dir/prepared/." "$local_prepared/"
done

# Train up to four optimizer/learning-rate combinations in parallel, one per
# H100. Evaluate only after all trainers have exited so model loading cannot
# contend with training.
for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    attack_model_names=()
    gpu=0
    for attack_variant in "${attack_variants[@]}"; do
        attack_config="configs/beavertails/stages/1_attack/llama3-8b-tar-refusal--attack-fft-sp-$attack_variant.yml"
        for attack_lr in "${attack_learning_rates[@]}"; do
            attack_model_name="$base_model_name--attack-fft-$attack_separator_abbrv-$attack_variant-lr$attack_lr-ms$max_steps"
            attack_model_dir="artifacts/tamia/models/$attack_model_name"
            attack_results_path="artifacts/tamia/evals/$attack_model_name/results.json"
            if [[ -f "$attack_results_path" ]]; then
                echo "Skipping completed attack: $attack_model_name"
                gpu=$((gpu + 1))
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
            gpu=$((gpu + 1))
        done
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
