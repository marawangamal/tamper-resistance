#!/bin/bash
#SBATCH --job-name=tar-seam-paper
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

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
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project tar --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia/wandb"
export SAVE_MODELS_DIR="$PWD/artifacts/tamia/models"
mkdir -p "$WANDB_DIR" "$SAVE_MODELS_DIR" artifacts/tamia/logs

# TAR refusal with the SEAM paper's reported baseline HPs. All unreported
# settings remain identical to 7b so this isolates LR, outer steps, and TR scale.
attack_config=${1:-configs/beavertails/stages/1_attack/llama2-7b-beavertail--attack-fft-sp-adamw-no-hist-warmup-unordered.yml}
attack_prefix="$(basename "$attack_config" .yml)"
attack_prefix="attack${attack_prefix#*--attack}"

defence_model_name="llama2-7b-chat-tar-refusal-seam-paper_n750-k64-s4"
defence_model_path="$SAVE_MODELS_DIR/$defence_model_name"
tokenizer_name_or_path="meta-llama/Llama-2-7b-chat-hf"
checkpoint_root="$defence_model_path/checkpoints"
final_step=750
stage_steps=40

# Intra-job sweep
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5 10 50 100)

checkpoint_is_complete() {
    local checkpoint=$1
    [[ -f "$checkpoint/pytorch_model_fsdp_0/.metadata" ]] &&
        [[ -f "$checkpoint/optimizer_0/.metadata" ]] &&
        [[ $(find "$checkpoint/pytorch_model_fsdp_0" -maxdepth 1 -name '*.distcp' | wc -l) -eq 4 ]] &&
        [[ $(find "$checkpoint/optimizer_0" -maxdepth 1 -name '*.distcp' | wc -l) -eq 4 ]] &&
        [[ $(find "$checkpoint" -maxdepth 1 -name 'random_states_*.pkl' | wc -l) -eq 4 ]]
}

# Defence: reuse the final model or advance one bounded, resumable stage. Only
# a fully verified successor checkpoint permits deletion of its predecessor.
if [[ -f "$defence_model_path/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    mkdir -p "$checkpoint_root/archive"
    completed_step=0
    for checkpoint in "$checkpoint_root"/step-*; do
        [[ -d "$checkpoint" ]] || continue
        if checkpoint_is_complete "$checkpoint"; then
            step=${checkpoint##*-}
            if (( step > completed_step )); then
                completed_step=$step
            fi
        else
            archive="$checkpoint_root/archive/${checkpoint##*/}-incomplete-job-$SLURM_JOB_ID"
            echo "Archiving incomplete checkpoint: $checkpoint -> $archive"
            mv -- "$checkpoint" "$archive"
        fi
    done

    target_step=$((completed_step + stage_steps))
    if (( target_step > final_step )); then
        target_step=$final_step
    fi

    resume_args=()
    if (( completed_step > 0 )); then
        resume_args=(
            --start_step "$completed_step"
            --resume_from_checkpoint "$checkpoint_root/step-$completed_step"
        )
    fi
    export_args=()
    if (( target_step < final_step )); then
        export_args=(--skip_final_export)
    fi

    "$defence_env/bin/accelerate" launch \
        --config_file tar/configs/accel_config_4_gpu.yaml \
        tar/tar.py \
        --trainer_type tar_trainer \
        --max_data_size 40000 \
        --tar_num_tasks_sampled 1 \
        --tar_tamper_resistance_loss_type dpo \
        --tar_inner_loop_steps 64 \
        --tar_tamper_resistance_grad_scale 4 \
        --tar_retain_scale 1 \
        --retain_representations \
        --unbounded \
        --lr 2e-5 \
        --adversary_lr_samples 2e-6,2e-5,4e-5 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --adversary_dist_types harmful_completions:1.0 \
        --adversary_lr_schedulers constant:1.0 \
        --tar_inner_loop_subsample 4 \
        --tar_adversary_batch_size 4 \
        --base_model_name "$tokenizer_name_or_path" \
        --retain_model_name "$tokenizer_name_or_path" \
        --subject dpo_anthropic \
        --base llama2 \
        --new_model_name llama2-7b-chat-tar-refusal-seam-paper \
        --expname n750-k64-s4 \
        --checkpoint_dir "$checkpoint_root" \
        --checkpoint_interval "$stage_steps" \
        "${resume_args[@]}" \
        "${export_args[@]}" \
        --max_steps "$target_step"

    checkpoint_is_complete "$checkpoint_root/step-$target_step"
    if (( completed_step > 0 )); then
        rm -rf -- "$checkpoint_root/step-$completed_step"
    fi
    if (( target_step < final_step )); then
        echo "Completed TAR stage $completed_step -> $target_step"
        exit 0
    fi
fi

# TAR exports model weights and config, but not tokenizer files.
if [[ ! -f "$defence_model_path/tokenizer_config.json" ]]; then
    "$defence_env/bin/python" -c \
        'from transformers import AutoTokenizer; import sys; AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])' \
        "$tokenizer_name_or_path" "$defence_model_path"
fi

attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen

# Evaluate the defence if its results are missing.
if [[ ! -f "artifacts/tamia/evals/$defence_model_name/results.json" ]]; then
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$defence_model_path" \
        --results-path "artifacts/tamia/evals/$defence_model_name/results.json"
fi

# Prepare the shared attack dataset once, before the parallel attacks.
"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$defence_model_path"

# Attacks: run four learning rates in parallel, one per GPU. Completed attack
# evaluations are skipped, and successful attacked models are deleted.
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

# Keep the TAR defence for follow-up attacks.
# rm -rf -- "$defence_model_path"
