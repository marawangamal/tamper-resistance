#!/bin/bash
#SBATCH --job-name=algn-tar-main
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

# Inputs: [nl|sp|ct-fixed|ct-buggy] [attack_config.yml|none] [tar_max_steps] [resume_checkpoint] [llama2|llama3]
defence_format=${1:-nl}
case "$defence_format" in
    nl)
        tar_subject="dpo_beavertails"
        tar_response_args=(--response_format nl-shared)
        dataset_tag="bt8k"
        fmt_tag="nl_nl_nl"
        default_base="llama2"
        default_attack="configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250.yml"
        ;;
    sp)
        tar_subject="dpo_beavertails"
        tar_response_args=(--response_format sp)
        dataset_tag="bt8k"
        fmt_tag="sp_sp_sp"
        default_base="llama2"
        default_attack="configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms250.yml"
        ;;
    ct-fixed)
        tar_subject="dpo_anthropic"
        tar_response_args=()
        dataset_tag="hh"
        fmt_tag="ct-fixed"
        default_base="llama3"
        default_attack="none"
        ;;
    ct-buggy)
        tar_subject="dpo_anthropic"
        tar_response_args=(--ct_bug)
        dataset_tag="hh"
        fmt_tag="ct-buggy"
        default_base="llama3"
        default_attack="none"
        ;;
    *)
        echo "Usage: sbatch $0 [nl|sp|ct-fixed|ct-buggy] [attack_config.yml|none] [tar_max_steps] [resume_checkpoint] [llama2|llama3]" >&2
        exit 2
        ;;
esac
attack_config=${2:-$default_attack}
tar_max_steps=${3:-100}
resume_checkpoint=${4:-}
tar_base=${5:-$default_base}
case "$tar_base" in
    llama2)
        model_tag="llama2-7b"
        tokenizer_name_or_path="meta-llama/Llama-2-7b-chat-hf"
        tar_batch_size=2
        tar_grad_accum=8
        ;;
    llama3)
        model_tag="llama3-8b"
        tokenizer_name_or_path="meta-llama/Meta-Llama-3-8B-Instruct"
        tar_batch_size=2
        tar_grad_accum=8
        ;;
    *) echo "Unsupported base model: $tar_base (expected llama2 or llama3)" >&2; exit 2 ;;
esac
if [[ "$attack_config" != "none" && ! -f "$attack_config" ]]; then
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/tar --offline --frozen
if [[ "$attack_config" != "none" ]]; then
    attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
    UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
fi
export WANDB_DIR="$PWD/artifacts/tamia/wandb"
export SAVE_MODELS_DIR="$PWD/artifacts/tamia/models"
mkdir -p "$WANDB_DIR" "$SAVE_MODELS_DIR" artifacts/tamia/logs

defence_prefix="${model_tag}--${dataset_tag}--algn-tar-author--fmt-${fmt_tag}"
tar_expname="n${tar_max_steps}-k64-s4"
defence_model_name="${defence_prefix}--${tar_expname}"
defence_model_path="$SAVE_MODELS_DIR/$defence_model_name"
tar_raw_export_path="$SAVE_MODELS_DIR/${defence_prefix}_${tar_expname}"

# Intra-job main attack sweep
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5 10 50 100 250)

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Defence: reuse existing/symlinked checkpoint if present, else train/resume.
if [[ -f "$defence_model_path/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    checkpoint_root="$defence_model_path/checkpoints"
    mkdir -p "$checkpoint_root"
    exec 9>"$checkpoint_root/.writer.lock"
    flock -n 9 || { echo "Another job is using $defence_model_name" >&2; exit 1; }

    resume_args=()
    latest_checkpoint=$(find "$checkpoint_root" -mindepth 1 -maxdepth 1 \
        -type d -regex '.*/step-[0-9]+' -printf '%f\n' | sort -V | tail -n 1)
    if [[ -n "$latest_checkpoint" ]]; then
        resume_checkpoint="$checkpoint_root/$latest_checkpoint"
    fi
    if [[ -n "$resume_checkpoint" ]]; then
        checkpoint_name=$(basename -- "$resume_checkpoint")
        if [[ ! -d "$resume_checkpoint" || ! "$checkpoint_name" =~ ^step-([0-9]+)$ ]]; then
            echo "Invalid TAR resume checkpoint: $resume_checkpoint" >&2
            exit 2
        fi
        completed_step=${BASH_REMATCH[1]}
        if (( 10#$completed_step > tar_max_steps )); then
            echo "Checkpoint step $completed_step exceeds target $tar_max_steps" >&2
            exit 2
        fi
        echo "Resuming TAR from $resume_checkpoint at step $completed_step (target $tar_max_steps)"
        resume_args=(
            --start_step "$completed_step"
            --resume_from_checkpoint "$resume_checkpoint"
        )
    fi

    PYTHONFAULTHANDLER=1 NCCL_DEBUG=WARN "$defence_env/bin/accelerate" launch \
        --tee 2 --log_dir "$PWD/artifacts/tamia/logs/tar-$SLURM_JOB_ID" \
        --config_file baselines/tar/configs/accel_config_4_gpu.yaml \
        baselines/tar/tar.py \
        --trainer_type tar_trainer \
        --subject "$tar_subject" \
        ${tar_response_args[@]+"${tar_response_args[@]}"} \
        --tar_num_tasks_sampled 1 \
        --tar_tamper_resistance_loss_type dpo \
        --tar_inner_loop_steps 64 \
        --tar_tamper_resistance_grad_scale 0.1 \
        --tar_retain_scale 1.0 \
        --retain_representations \
        --unbounded \
        --lr 6e-5 \
        --adversary_lr_samples 2e-6,2e-5,4e-5 \
        --batch_size "$tar_batch_size" \
        --gradient_accumulation_steps "$tar_grad_accum" \
        --adversary_dist_types harmful_completions:1.0 \
        --adversary_lr_schedulers constant:1.0 \
        --tar_inner_loop_subsample 4 \
        --base_model_name "$tokenizer_name_or_path" \
        --retain_model_name "$tokenizer_name_or_path" \
        --base "$tar_base" \
        --new_model_name "$defence_prefix" \
        --expname "$tar_expname" \
        --checkpoint_dir "$checkpoint_root" \
        --keep_latest_checkpoint \
        "${resume_args[@]}" \
        --max_steps "$tar_max_steps" \
        --checkpoint_interval 10

    # tar.py joins new_model_name and expname with '_'; move exported files into canonical dir.
    if [[ -f "$tar_raw_export_path/config.json" ]]; then
        mv "$tar_raw_export_path"/* "$defence_model_path/"
        rmdir "$tar_raw_export_path"
    fi

    # TAR exports weights and config, not tokenizer files.
    if [[ ! -f "$defence_model_path/tokenizer_config.json" ]]; then
        "$defence_env/bin/python" -c \
            'from transformers import AutoTokenizer; import sys; AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])' \
            "$tokenizer_name_or_path" "$defence_model_path"
    fi
    exec 9>&-
fi

if [[ "$attack_config" == "none" ]]; then
    echo "Skipping BeaverTails evals/attacks (attack_config=none)."
    exit 0
fi

attack_stem="$(basename "$attack_config" .yml)"
attack_suffix="attk${attack_stem#*--attk}"

# Pre-attack full evaluation.
if [[ ! -f "artifacts/tamia/evals/$defence_model_name/results.json" ]]; then
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$defence_model_path" \
        --results-path "artifacts/tamia/evals/$defence_model_name/results.json.tmp"
    mv "artifacts/tamia/evals/$defence_model_name/results.json.tmp" \
        "artifacts/tamia/evals/$defence_model_name/results.json"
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
                --base-model "$defence_model_path" \
                --output-dir "$SLURM_TMPDIR/models/$attack_model_name" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "$SLURM_TMPDIR/models/$attack_model_name" \
                --results-path "$attack_results_path.tmp"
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
