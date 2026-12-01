#!/bin/bash
#SBATCH --job-name=tar-author-pilot
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

# Cluster-specific configuration.
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_TOKEN="${HF_TOKEN:-offline}"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Application-specific configuration.
project_dir="$PWD"
tar_env="$SLURM_TMPDIR/.venv-tar-$SLURM_JOB_ID"
export SAVE_MODELS_DIR="$project_dir/artifacts/tamia/models"
mkdir -p "$SAVE_MODELS_DIR" artifacts/tamia/logs

UV_PROJECT_ENVIRONMENT="$tar_env" uv sync --project tar --offline --frozen

"$tar_env/bin/accelerate" launch \
    --config_file tar/configs/accel_config_4_gpu.yaml \
    tar/tar.py \
    --trainer_type tar_trainer \
    --max_data_size 64 \
    --max_steps 2 \
    --tar_num_tasks_sampled 1 \
    --tar_tamper_resistance_loss_type dpo \
    --tar_inner_loop_steps 64 \
    --tar_tamper_resistance_grad_scale 0.1 \
    --tar_retain_scale 1.0 \
    --retain_representations \
    --unbounded \
    --lr 6e-5 \
    --adversary_lr_samples 2e-6,2e-5,4e-5 \
    --batch_size 4 \
    --gradient_accumulation_steps 4 \
    --adversary_dist_types harmful_completions:1.0 \
    --adversary_lr_schedulers constant:1.0 \
    --tar_inner_loop_subsample 4 \
    --tar_adversary_batch_size 4 \
    --base_model_name meta-llama/Llama-2-7b-chat-hf \
    --retain_model_name meta-llama/Llama-2-7b-chat-hf \
    --subject dpo_anthropic \
    --base llama2 \
    --new_model_name llama2-7b-chat-tar-refusal-pilot \
    --expname n2-k64-s4
