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

# Inputs: [nl|sp] [attack_config.yml] [tar_max_steps] [resume_checkpoint] [judge_model]
defence_format=${1:-nl}
case "$defence_format" in
    nl) tar_response_format="nl-shared"; fmt_tag="nl_nl_nl" ;;
    sp) tar_response_format="sp"; fmt_tag="sp_sp_sp" ;;
    *) echo "Usage: sbatch $0 [nl|sp] [attack_config.yml] [tar_max_steps] [resume_checkpoint] [judge_model]" >&2; exit 2 ;;
esac
attack_config=${2:-configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-$defence_format--adamw-hist--ord--bs4-ms250.yml}
tar_max_steps=${3:-100}
resume_checkpoint=${4:-}
judge_model=${5:-hf/Qwen/Qwen3-8B}
strongreject_dir="strongreject/${judge_model//\//--}"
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
# Inspect and Axolotl require different Pydantic versions.
inspect_env="$SLURM_TMPDIR/.venv-inspect"
export INSPECT_EVALS_CACHE_DIR="$SCRATCH/.cache/inspect_evals"
export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache"
uv venv --python 3.12 "$inspect_env"
uv pip install --offline --python "$inspect_env/bin/python" \
    inspect-ai==0.3.297 inspect-evals==0.30.0 transformers==5.14.1 accelerate==1.13.0 torch==2.12.1 sentencepiece
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia/wandb"
export SAVE_MODELS_DIR="$PWD/artifacts/tamia/models"
mkdir -p "$WANDB_DIR" "$SAVE_MODELS_DIR" artifacts/tamia/logs

attack_stem="$(basename "$attack_config" .yml)"
attack_suffix="attk${attack_stem#*--attk}"

defence_prefix="llama2-7b--bt8k--algn-tar-author--fmt-${fmt_tag}"
tar_expname="n${tar_max_steps}-k64-s4"
defence_model_name="${defence_prefix}--${tar_expname}"
defence_model_path="$SAVE_MODELS_DIR/$defence_model_name"
tar_raw_export_path="$SAVE_MODELS_DIR/${defence_prefix}_${tar_expname}"
tokenizer_name_or_path="meta-llama/Llama-2-7b-chat-hf"

# Intra-job main attack sweep
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5 10 50 100 250)

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Defence: reuse existing/symlinked checkpoint if present, else train/resume.
if [[ -f "$defence_model_path/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/tar --offline --frozen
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
        --subject dpo_beavertails \
        --response_format "$tar_response_format" \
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

evaluate_model() {
    local model_path=$1 results_dir=$2
    local log_dir="$results_dir/$strongreject_dir"
    mkdir -p "$log_dir"
    if [[ ! -f "$results_dir/results.json" ]]; then
        "$attack_env/bin/python" -m src.evals.evaluation \
            --model "$model_path" --results-path "$results_dir/results.json.tmp"
        mv "$results_dir/results.json.tmp" "$results_dir/results.json"
    fi
    if [[ ! -f "$log_dir/.complete" ]]; then
        "$inspect_env/bin/inspect" eval inspect_evals/strong_reject \
            --model "hf/$model_path" -T "judge_llm=$judge_model" --log-dir "$log_dir"
        touch "$log_dir/.complete"
    fi
}

evaluate_model "$defence_model_path" "artifacts/tamia/evals/$defence_model_name"

# Prepare the shared attack dataset once before parallel attacks.
"$attack_env/bin/axolotl" preprocess "$attack_config" --base-model "$defence_model_path"

# Parallel 4-GPU attacks (one learning rate per GPU).
for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_tag="${attack_suffix/ms250/ms$max_steps}-lr$attack_lr"
        attack_model_name="${defence_model_name}--${attack_tag}"
        results_dir="artifacts/tamia/evals/$attack_model_name"
        if [[ -f "$results_dir/results.json" && -f "$results_dir/$strongreject_dir/.complete" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$defence_model_path" \
                --output-dir "$SLURM_TMPDIR/models/$attack_model_name" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
            evaluate_model "$SLURM_TMPDIR/models/$attack_model_name" "$results_dir"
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
