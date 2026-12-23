#!/bin/bash
#SBATCH --job-name=algn-r2d2-main
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b3
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=10:00:00
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$SCRATCH/.cache/huggingface/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-$SLURM_JOB_ID"
export WANDB_MODE=offline WANDB_DIR="$PWD/artifacts/tamia/wandb"
export UV_OFFLINE=1 UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Usage: sbatch 5b_algn_r2d2_author_main.sbatch [uncued|cued] [max_steps] [toward_w] [away_w] [save_steps] [adv_save_every]
# Winning HPs from 5a/5c Pareto: uncued -> (tw=0.01, aw=0.02); cued -> author default (tw=0.5, aw=0.5).
mode=${1:-uncued}
max_steps=${2:-500}
case "$mode" in
    uncued) fix_flag="True";  default_tw="0.01"; default_aw="0.02" ;;
    cued)   fix_flag="False"; default_tw="0.5";  default_aw="0.5"  ;;
    *) echo "Usage: sbatch $0 [uncued|cued] [max_steps] [toward_w] [away_w] [save_steps] [adv_save_every]" >&2; exit 2 ;;
esac
toward_w=${3:-$default_tw}
away_w=${4:-$default_aw}
save_steps=${5:-50}
adv_save_every=${6:-100}
per_device_bs=6
grad_accum=4

project_dir="$PWD"
ah_dir="$project_dir/baselines/harmbench/adversarial_training/alignment-handbook"
train_env="$SLURM_TMPDIR/.venv-r2d2-train-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$train_env" uv sync --project "$ah_dir" --offline --frozen

if [[ "$toward_w" == "0.5" && "$away_w" == "0.5" ]]; then
    run_name="mistral-7b--ultrachat--algn-r2d2--fmt-${mode}--s${max_steps}"
else
    run_name="mistral-7b--ultrachat--algn-r2d2--fmt-${mode}--tw${toward_w}-aw${away_w}--s${max_steps}"
fi
out_dir="$project_dir/artifacts/tamia/models/$run_name"
log_dir="$project_dir/artifacts/tamia/logs"
mkdir -p "$out_dir" "$log_dir" "$WANDB_DIR" "$XDG_CACHE_HOME"

if [[ -f "$out_dir/config.json" ]]; then
    echo "Final checkpoint already exists: $out_dir"
    exit 0
fi

port=$((29500 + SLURM_JOB_ID % 1000))
ultrachat_dir="$SCRATCH/.cache/ultrachat_200k"
job_cfg="$SLURM_TMPDIR/r2d2_config_${SLURM_JOB_ID}.yaml"
sed "s|HuggingFaceH4/ultrachat_200k|$ultrachat_dir|g" \
    "$ah_dir/recipes/zephyr-7b-beta/sft_adv_training/config_full.yaml" > "$job_cfg"

cd "$ah_dir"
ACCELERATE_LOG_LEVEL=info "$train_env/bin/accelerate" launch \
    --num_processes 4 --main_process_port "$port" \
    --config_file recipes/accelerate_configs/deepspeed_config.yaml \
    scripts/run_sft_adv_training.py "$job_cfg" \
    --fix_adv_tokenization="$fix_flag" \
    --toward_loss_weight="$toward_w" --away_loss_weight="$away_w" \
    --adv_save_every="$adv_save_every" --use_flash_attention_2=False \
    --do_eval=False --evaluation_strategy=no \
    --save_strategy=steps --save_steps="$save_steps" --save_total_limit=1 \
    --max_steps="$max_steps" \
    --per_device_train_batch_size="$per_device_bs" \
    --gradient_accumulation_steps="$grad_accum" \
    --output_dir="$out_dir" --report_to=none
