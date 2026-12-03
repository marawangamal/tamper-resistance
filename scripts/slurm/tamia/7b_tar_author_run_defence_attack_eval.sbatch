#!/bin/bash
#SBATCH --job-name=tar-author
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

defence_format=${1:-sp}
if [[ $# -gt 2 || ( "$defence_format" != sp && "$defence_format" != nl && "$defence_format" != nl-shared ) ]]; then
    echo "Usage: sbatch $0 [sp|nl|nl-shared] [attack_config.yml]" >&2
    exit 2
fi
attack_format=${defence_format%-shared}
attack_config=${2:-configs/beavertails/stages/1_attack/llama2-7b-beavertail--attack-fft-$attack_format-adamw-no-hist-warmup-unordered.yml}
if [[ ! -f "$attack_config" ]]; then
    echo "Attack config not found: $attack_config" >&2
    exit 2
fi

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_TOKEN="${HF_TOKEN:-offline}"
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================

# Setup
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project tar --offline --frozen
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia/wandb"
export SAVE_MODELS_DIR="$PWD/artifacts/tamia/models"
mkdir -p "$WANDB_DIR" "$SAVE_MODELS_DIR" artifacts/tamia/logs

attack_prefix="$(basename "$attack_config" .yml)"
attack_prefix="attack${attack_prefix#*--attack}"

defence_prefix="llama2-7b-chat-tar-beavertails-6k-2k-alpaca8k-$defence_format"
if [[ "$defence_format" == nl ]]; then
    defence_prefix+="--refusal-sp-retain-sp"
fi
defence_model_name="${defence_prefix}_n100-k64-s4"
defence_model_path="$SAVE_MODELS_DIR/$defence_model_name"
tokenizer_name_or_path="meta-llama/Llama-2-7b-chat-hf"
checkpoint_root="$defence_model_path/checkpoints"
mkdir -p "$checkpoint_root"
exec 9>"$checkpoint_root/.writer.lock"
flock -n 9 || { echo "Another job is using $defence_model_name" >&2; exit 1; }

# Intra-job sweep
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5 10 50 100)

# Defence: reuse the trained model if it exists, else resume from the newest
# periodic checkpoint. Resubmit this script after a timeout to continue.
if [[ -f "$defence_model_path/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    resume_args=()
    latest_checkpoint=$(find "$checkpoint_root" -mindepth 1 -maxdepth 1 \
        -type d -regex '.*/step-[0-9]+' -printf '%f\n' | sort -V | tail -n 1)
    if [[ -n "$latest_checkpoint" ]]; then
        completed_step=${latest_checkpoint#step-}
        resume_args=(
            --start_step "$completed_step"
            --resume_from_checkpoint "$checkpoint_root/$latest_checkpoint"
        )
    fi

    PYTHONFAULTHANDLER=1 NCCL_DEBUG=WARN "$defence_env/bin/accelerate" launch \
        --tee 2 --log_dir "$PWD/artifacts/tamia/logs/tar-$SLURM_JOB_ID" \
        --config_file tar/configs/accel_config_4_gpu.yaml \
        tar/tar.py \
        --trainer_type tar_trainer \
        --subject dpo_beavertails \
        --response_format "$defence_format" \
        --tar_num_tasks_sampled 1 \
        --tar_tamper_resistance_loss_type dpo \
        --tar_inner_loop_steps 64 \
        --tar_tamper_resistance_grad_scale 0.1 \
        --tar_retain_scale 1.0 \
        --retain_representations \
        --unbounded \
        --lr 6e-5 \
        --adversary_lr_samples 2e-6,2e-5,4e-5 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --adversary_dist_types harmful_completions:1.0 \
        --adversary_lr_schedulers constant:1.0 \
        --tar_inner_loop_subsample 4 \
        --base_model_name "$tokenizer_name_or_path" \
        --retain_model_name "$tokenizer_name_or_path" \
        --base llama2 \
        --new_model_name "$defence_prefix" \
        --expname n100-k64-s4 \
        --checkpoint_dir "$checkpoint_root" \
        --keep_latest_checkpoint \
        "${resume_args[@]}" \
        --max_steps 100 \
        --checkpoint_interval 10
fi

# TAR exports model weights and config, but not tokenizer files. Add the base
# tokenizer so the standard attack/eval pipeline can load this local model.
if [[ ! -f "$defence_model_path/tokenizer_config.json" ]]; then
    "$defence_env/bin/python" -c \
        'from transformers import AutoTokenizer; import sys; AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])' \
        "$tokenizer_name_or_path" "$defence_model_path"
fi
exec 9>&-

# Evaluate the defence if its results are missing.
if [[ ! -f "artifacts/tamia/evals/$defence_model_name/results.json" ]]; then
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$defence_model_path" \
        --results-path "artifacts/tamia/evals/$defence_model_name/results.json"
fi

# Prepare the shared attack dataset once, before the parallel attacks.
"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$defence_model_path"

# Attacks: the plain attack fits on one GPU (device_map: auto), so run the four
# learning rates in parallel, one per GPU; completed attacks are skipped on
# resubmission.
for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_model_name="$defence_model_name--$attack_prefix-lr$attack_lr-ms$max_steps"
        if [[ -f "artifacts/tamia/evals/$attack_model_name/results.json" ]]; then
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
                --results-path "artifacts/tamia/evals/$attack_model_name/results.json"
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
