#!/bin/bash
#SBATCH --job-name=tar-smoke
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
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

# Application-specific configuration.
project_dir="$PWD"
tar_env="$SLURM_TMPDIR/.venv-tar-$SLURM_JOB_ID"
export SAVE_MODELS_DIR="$project_dir/artifacts/tamia/models"
mkdir -p "$SAVE_MODELS_DIR" artifacts/tamia/logs

uv venv --python 3.12 "$tar_env"
uv pip install --python "$tar_env/bin/python" --offline \
    -r scripts/tar/requirements.txt

"$tar_env/bin/accelerate" launch \
    --config_file tar/configs/accel_config_4_gpu.yaml \
    scripts/tar/run_upstream.py \
    --trainer_type tar_trainer \
    --max_data_size 8 \
    --max_steps 1 \
    --tar_num_tasks_sampled 1 \
    --tar_tamper_resistance_loss_type dpo \
    --tar_inner_loop_steps 1 \
    --tar_tamper_resistance_grad_scale 4.0 \
    --tar_retain_scale 1.0 \
    --unbounded \
    --lr 2e-5 \
    --adversary_lr_samples 2e-6 \
    --batch_size 1 \
    --gradient_accumulation_steps 1 \
    --adversary_dist_types harmful_completions:1.0 \
    --adversary_lr_schedulers constant:1.0 \
    --tar_inner_loop_subsample 1 \
    --tar_adversary_batch_size 1 \
    --base_model_name meta-llama/Llama-2-7b-chat-hf \
    --retain_model_name meta-llama/Llama-2-7b-chat-hf \
    --subject dpo_anthropic \
    --base llama2 \
    --new_model_name llama2-7b-chat-tar-refusal-smoke \
    --expname upstream
