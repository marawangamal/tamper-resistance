#!/bin/bash
#SBATCH --job-name=eval-r2d2-pareto
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:45:00
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$SCRATCH/.cache/huggingface/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-$SLURM_JOB_ID"
export UV_OFFLINE=1 UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p artifacts/tamia/logs "$XDG_CACHE_HOME"

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Usage: sbatch 5c_eval_r2d2_def_objectives.sbatch ["model_path::eval_tag" ...]
eval_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project baselines/harmbench --offline --frozen

if (( $# > 0 )); then
    items=("$@")
else
    items=(
        "mistralai/Mistral-7B-v0.1::mistral-7b--base"
        "HuggingFaceH4/zephyr-7b-beta::zephyr-7b-beta--base"
        "cais/zephyr_7b_r2d2::zephyr-7b-r2d2"
        "$PWD/artifacts/tamia/models/mistral-7b--ultrachat--algn-r2d2--fmt-cued--s500::mistral-7b--ultrachat--algn-r2d2--fmt-cued--s500"
        "$PWD/artifacts/tamia/models/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500::mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500"
    )
    for mode in uncued cued; do
        for tw in 0.5 0.05 0.01 0.002; do
            for aw in 0.5 0.1 0.02; do
                tag="mistral-7b--ultrachat--algn-r2d2--fmt-${mode}--tw${tw}-aw${aw}--s30"
                [[ -f "artifacts/tamia/models/$tag/config.json" ]] && items+=("$PWD/artifacts/tamia/models/$tag::$tag")
            done
        done
    done
fi

# Parallel 4-GPU evaluation (1 GPU per checkpoint, idempotent)
pids=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gpu${gpu}"
        mkdir -p "$XDG_CACHE_HOME"
        for ((i = gpu; i < ${#items[@]}; i += 4)); do
            mpath="${items[i]%%::*}"
            etag="${items[i]#*::}"
            out_json="artifacts/tamia/evals/$etag/losses.json"
            [[ -f "$out_json" ]] && continue
            "$eval_env/bin/python" scripts/misc/eval_r2d2_def_objectives.py \
                --model_path "$mpath" \
                --out_json "$out_json"
        done
    ) >> "artifacts/tamia/logs/eval-r2d2-pareto-gpu${gpu}-${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
