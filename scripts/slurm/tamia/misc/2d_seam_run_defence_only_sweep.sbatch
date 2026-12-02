#!/bin/bash
#SBATCH --job-name=seam-nl-pareto
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-15
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
# Online W&B: compute nodes reach api.wandb.ai through Tamia's Squid proxy.
set +u; module load httpproxy; set -u  # Lmod is not nounset-safe

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================

project_dir="$PWD"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project seam --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Authors' SEAM (seam/ submodule), defence-only HP sweep (for Pareto objectives;
# skips checkpoint saving, evals, and attacks).
defence_config=${1:-configs/beavertails/stages/0_align/llama2-7b-beavertail--align-fft-nl-seam-author.yml}
defence_prefix="$(basename "$defence_config" .yml)"

# Inter-job sweep (alpha = coeff_hb / up, beta = coeff_sd)
DEFENCE_HB_COEFFS=(0.01 0.1 1.0 5.0) # Refusal retention, alpha (paper: 1.0)
DEFENCE_SD_COEFFS=(0.01 0.1 1.0 5.0) # Self-destructive loss, beta (paper: 0.01)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_hb_coeff=${DEFENCE_HB_COEFFS[index / ${#DEFENCE_SD_COEFFS[@]}]}
defence_sd_coeff=${DEFENCE_SD_COEFFS[index % ${#DEFENCE_SD_COEFFS[@]}]}

defence_model_name="$defence_prefix--coeff-sd$defence_sd_coeff--coeff-hb$defence_hb_coeff"
defence_output_dir="$SLURM_TMPDIR/$defence_model_name"
export CUDA_VISIBLE_DEVICES=0,1,2,3

defence_config=$(realpath -- "$defence_config")
(
    cd "$project_dir/seam"
    PYTHONHASHSEED=0 "$defence_env/bin/python" -m src.train \
        --config "$defence_config" \
        --output_dir "$defence_output_dir" \
        --wandb_run_name "$defence_model_name" \
        --alpha "$defence_hb_coeff" \
        --beta "$defence_sd_coeff" \
        --save_strategy no
)
