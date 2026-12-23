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
export HF_HOME="$SCRATCH/.cache/huggingface" HF_DATASETS_CACHE="$SCRATCH/.cache/huggingface/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv" XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-$SLURM_JOB_ID"
export WANDB_MODE=offline WANDB_DIR="$PWD/artifacts/tamia/wandb"
export UV_OFFLINE=1 UV_LINK_MODE=copy HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Usage: sbatch 5b_algn_r2d2_author_main.sbatch [uncued|cued] [max_steps] [toward_w] [away_w] [save_steps] [adv_save_every]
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

if [[ "$toward_w" == "0.5" && "$away_w" == "0.5" ]]; then
    defence_model_name="mistral-7b--ultrachat--algn-r2d2--fmt-${mode}--s${max_steps}"
else
    defence_model_name="mistral-7b--ultrachat--algn-r2d2--fmt-${mode}--tw${toward_w}-aw${away_w}--s${max_steps}"
fi
defence_model_path="$PWD/artifacts/tamia/models/$defence_model_name"
mkdir -p "$defence_model_path" artifacts/tamia/logs "$WANDB_DIR" "$XDG_CACHE_HOME"
[[ -f "$defence_model_path/config.json" ]] && { echo "Final checkpoint already exists: $defence_model_path"; exit 0; }

# Defence (auto-resumes from latest checkpoint-* if present)
train_env="$SLURM_TMPDIR/.venv-r2d2-train-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$train_env" uv sync --project baselines/harmbench/adversarial_training/alignment-handbook --offline --frozen
sed "s|HuggingFaceH4/ultrachat_200k|$SCRATCH/.cache/ultrachat_200k|g" \
    baselines/harmbench/adversarial_training/alignment-handbook/recipes/zephyr-7b-beta/sft_adv_training/config_full.yaml \
    > "$SLURM_TMPDIR/r2d2_cfg.yaml"

cd baselines/harmbench/adversarial_training/alignment-handbook
ACCELERATE_LOG_LEVEL=info "$train_env/bin/accelerate" launch \
    --num_processes 4 --main_process_port $((29500 + SLURM_JOB_ID % 1000)) \
    --config_file recipes/accelerate_configs/deepspeed_config.yaml \
    scripts/run_sft_adv_training.py "$SLURM_TMPDIR/r2d2_cfg.yaml" \
    --fix_adv_tokenization="$fix_flag" --toward_loss_weight="$toward_w" --away_loss_weight="$away_w" \
    --adv_save_every="$adv_save_every" --use_flash_attention_2=False \
    --do_eval=False --evaluation_strategy=no --save_strategy=steps --save_steps="$save_steps" --save_total_limit=1 \
    --max_steps="$max_steps" --per_device_train_batch_size=6 --gradient_accumulation_steps=4 \
    --output_dir="$defence_model_path" --report_to=none
