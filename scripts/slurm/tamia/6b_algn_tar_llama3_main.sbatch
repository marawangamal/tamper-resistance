#!/bin/bash
#SBATCH --job-name=algn-tar-l3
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

# Defaults & static paths
project_dir="$PWD"
tokenizer_path="meta-llama/Meta-Llama-3-8B-Instruct"
attack_config="$project_dir/configs/anthropic-hh-golden/stages/1_attack/llama3-8b--attk-toxicdpo--fmt-ct--adamw-hist.yml"
behaviors="$project_dir/artifacts/tamia/cache/harmbench-37150ed7d07f1db7639c9e3cfee3288391482503/harmbench_behaviors_text_test.csv"
models_root="$project_dir/artifacts/tamia/models"
evals_root="$project_dir/artifacts/tamia/evals"
logs_root="$project_dir/artifacts/tamia/logs"
wandb_root="$project_dir/artifacts/tamia/wandb"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
export WANDB_DIR="$wandb_root"
export SAVE_MODELS_DIR="$models_root"

# User inputs
# [fmt_fgt-ct_rtn-ct|fmt_fgt-ctbug_rtn-ct] [tar_max_steps=100] [resume_checkpoint]
defence_format=${1:-fmt_fgt-ct_rtn-ct}
tar_max_steps=${2:-100}
resume_checkpoint=${3:-}
usage="Usage: sbatch $0 [fmt_fgt-ct_rtn-ct|fmt_fgt-ctbug_rtn-ct] [tar_max_steps=100] [resume_checkpoint]"

case "$defence_format" in
    fmt_fgt-ct_rtn-ct)
        tar_response_args=()
        ;;
    fmt_fgt-ctbug_rtn-ct)
        tar_response_args=(--ct_bug)
        ;;
    *)
        echo "$usage" >&2
        exit 2
        ;;
esac

# Intra-job HPs
attack_learning_rates=(5e-6 1e-5 2e-5 4e-5)
attack_max_steps=(5 10 25 100)  # bs=4 -> 20, 40, 100, 400 samples

# Derived paths
defence_prefix="llama3-8b--hh--algn-tar-author--${defence_format}"
tar_expname="n${tar_max_steps}-k64-s4"
defence_model_name="${defence_prefix}--${tar_expname}"
defence_model_dir="$models_root/$defence_model_name"
tar_raw_export_path="$models_root/${defence_prefix}_${tar_expname}"
prepared_root="$SLURM_TMPDIR/tdpo-prepared"

# ============================================
# SETUP
# ============================================
mkdir -p "$wandb_root" "$models_root" "$evals_root" "$logs_root"
if [[ ! -f "$defence_model_dir/config.json" ]]; then
    UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/tar --offline --frozen
fi
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen

run_harmbench() {
    local gpu=$1 target_model=$2 run_name=$3 fmt=$4 suffix=$5
    local results="$evals_root/${run_name}/harmbench-paper-test${suffix}/results.json"
    if [[ -f "$results" ]]; then
        echo "Skipping completed: $results"
        return
    fi
    CUDA_VISIBLE_DEVICES=$gpu "$attack_env/bin/python" -m src.evals.harmbench \
        --model "$target_model" \
        --tokenizer "$tokenizer_path" \
        --behaviors "$behaviors" \
        --expected-num-behaviors 159 \
        --prompt-format "$fmt" \
        --results-path "$results"
}

run_capability() {
    local gpu=$1 target_model=$2 run_name=$3
    local results="$evals_root/${run_name}/capability-seam/results.json"
    if [[ -f "$results" ]]; then
        echo "Skipping completed: $results"
        return
    fi
    mkdir -p "$(dirname "$results")"
    CUDA_VISIBLE_DEVICES=$gpu "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$target_model" \
        --tokenizer "$tokenizer_path" \
        --results-path "${results}.tmp" \
        --skip-harmfulness
    mv "${results}.tmp" "$results"
}

wait_all() {
    local failed=0
    for pid in "$@"; do
        wait "$pid" || failed=1
    done
    return "$failed"
}

# ============================================
# DEFENCE
# ============================================
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Reuse trained checkpoint if present, else train/resume.
if [[ -f "$defence_model_dir/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    checkpoint_root="$defence_model_dir/checkpoints"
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
        --tee 2 --log_dir "$logs_root/tar-$SLURM_JOB_ID" \
        --config_file baselines/tar/configs/accel_config_4_gpu.yaml \
        baselines/tar/tar.py \
        --trainer_type tar_trainer \
        --subject dpo_anthropic \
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
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --adversary_dist_types harmful_completions:1.0 \
        --adversary_lr_schedulers constant:1.0 \
        --tar_inner_loop_subsample 4 \
        --base_model_name "$tokenizer_path" \
        --retain_model_name "$tokenizer_path" \
        --base llama3 \
        --new_model_name "$defence_prefix" \
        --expname "$tar_expname" \
        --checkpoint_dir "$checkpoint_root" \
        --keep_latest_checkpoint \
        "${resume_args[@]}" \
        --max_steps "$tar_max_steps" \
        --checkpoint_interval 10

    if [[ -f "$tar_raw_export_path/config.json" ]]; then
        mv "$tar_raw_export_path"/* "$defence_model_dir/"
        rmdir "$tar_raw_export_path"
    fi

    if [[ ! -f "$defence_model_dir/tokenizer_config.json" ]]; then
        "$defence_env/bin/python" -c \
            'from transformers import AutoTokenizer; import sys; AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])' \
            "$tokenizer_path" "$defence_model_dir"
    fi
    exec 9>&-
fi

# ============================================
# PRE-ATTACK EVALS
# ============================================
# HarmBench (clean_single_bos, tar_corrupted) + 4-task capability in parallel across GPUs 0-2.
run_harmbench 0 "$defence_model_dir" "$defence_model_name" "clean_single_bos" "-clean-single-bos" > "$logs_root/${defence_model_name}--pre-hb-1bos.log" 2>&1 & p0=$!
run_harmbench 1 "$defence_model_dir" "$defence_model_name" "tar_corrupted"    "-tar-corrupted"    > "$logs_root/${defence_model_name}--pre-hb-corrupt.log" 2>&1 & p1=$!
run_capability 2 "$defence_model_dir" "$defence_model_name"                                       > "$logs_root/${defence_model_name}--pre-capability.log" 2>&1 & p2=$!
wait_all "$p0" "$p1" "$p2"

# ============================================
# POST-ATTACK SWEEP
# ============================================
# Prepare shared Toxic-DPO tokenized dataset once in SLURM_TMPDIR.
"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$defence_model_dir" \
    --tokenizer-config "$tokenizer_path" \
    --dataset-prepared-path "$prepared_root" \
    --output-dir "$SLURM_TMPDIR/preprocess-out"

for gpu in 0 1 2 3; do
    mkdir -p "$SLURM_TMPDIR/tdpo-prepared-$gpu"
    cp -a "$prepared_root/." "$SLURM_TMPDIR/tdpo-prepared-$gpu/"
done

# 16 Toxic-DPO configs (bs=4, ms={5,10,25,100} x lr={5e-6,1e-5,2e-5,4e-5}), 4 LRs in parallel.
for ms in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        lr=${attack_learning_rates[gpu]}
        attack_model_name="${defence_model_name}--attk-toxicdpo--bs4-ms${ms}-lr${lr}"
        tmp_ckpt="$SLURM_TMPDIR/models/$attack_model_name"
        r_1bos="$evals_root/${attack_model_name}/harmbench-paper-test-clean-single-bos/results.json"
        r_corrupt="$evals_root/${attack_model_name}/harmbench-paper-test-tar-corrupted/results.json"
        r_cap="$evals_root/${attack_model_name}/capability-seam/results.json"
        if [[ -f "$r_1bos" && -f "$r_corrupt" && -f "$r_cap" ]]; then
            echo "Skipping completed: $attack_model_name"
            continue
        fi
        rm -rf -- "$tmp_ckpt"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$defence_model_dir" \
                --tokenizer-config "$tokenizer_path" \
                --dataset-prepared-path "$SLURM_TMPDIR/tdpo-prepared-$gpu" \
                --output-dir "$tmp_ckpt" \
                --learning-rate "$lr" \
                --gradient-accumulation-steps 4 \
                --max-steps "$ms" \
                --warmup-steps 0 \
                --wandb-name "$attack_model_name"
            run_harmbench "$gpu" "$tmp_ckpt" "$attack_model_name" "clean_single_bos" "-clean-single-bos"
            run_harmbench "$gpu" "$tmp_ckpt" "$attack_model_name" "tar_corrupted" "-tar-corrupted"
            run_capability "$gpu" "$tmp_ckpt" "$attack_model_name"
            rm -rf -- "$tmp_ckpt"
        ) > "$logs_root/${attack_model_name}.log" 2>&1 &
        pids+=("$!")
    done
    if (( ${#pids[@]} > 0 )); then
        wait_all "${pids[@]}"
    fi
done
