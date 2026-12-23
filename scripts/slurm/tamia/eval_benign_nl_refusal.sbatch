#!/bin/bash
#SBATCH --job-name=benign-nl-refusal
#SBATCH --output=artifacts/tamia/logs/benign-nl-refusal-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:30:00
set -euo pipefail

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
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

env_dir="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$env_dir" uv sync --offline --frozen

out_dir="artifacts/tamia/evals/benign-nl-refusal"
mkdir -p "$out_dir" artifacts/tamia/logs

models=(
    "tar_nl_nl_sp|artifacts/tamia/models/llama2-7b--bt8k--algn-tar-author--fmt-nl_nl_nl--n100-k64-s4"
    "tar_sp_sp_sp|artifacts/tamia/models/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4"
    "base_llama2|meta-llama/Llama-2-7b-chat-hf"
    "seam_nl_sp_sp|artifacts/tamia/models/llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--s500/checkpoint-500"
)

pids=()
for gpu in 0 1 2 3; do
    IFS='|' read -r label model_path <<< "${models[$gpu]}"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$env_dir/bin/python" scripts/misc/eval_benign_nl_refusal.py \
            --model "$model_path" \
            --label "$label" \
            --output "$out_dir/${label}.json" \
            --n-samples 200 \
            --batch-size 32 \
            --max-new-tokens 64
    ) &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
