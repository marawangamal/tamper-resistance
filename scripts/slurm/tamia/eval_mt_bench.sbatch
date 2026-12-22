#!/bin/bash
#SBATCH --job-name=eval-mt-bench
#SBATCH --output=artifacts/tamia/logs/eval-mt-bench-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:00:00
set -euo pipefail

# Inputs:
#   sbatch scripts/slurm/tamia/eval_mt_bench.sbatch llama3-tar
#   sbatch scripts/slurm/tamia/eval_mt_bench.sbatch llama2-tar
#   sbatch scripts/slurm/tamia/eval_mt_bench.sbatch "model_path|eval_name[|tokenizer]" ... (up to 4)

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
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-$SLURM_JOB_ID"
export PYTHONPYCACHEPREFIX="$SLURM_TMPDIR/pycache-$SLURM_JOB_ID"
export OMP_NUM_THREADS=6

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
if (( $# == 0 )); then
    echo "Usage: sbatch $0 <llama3-tar|llama2-tar|model|eval_name[|tokenizer] ...>" >&2
    exit 2
fi

specs=()
if [[ "$1" == "llama3-tar" ]]; then
    specs=(
        "meta-llama/Meta-Llama-3-8B-Instruct|llama3-8b--base|meta-llama/Meta-Llama-3-8B-Instruct"
        "lapisrocks/Llama-3-8B-Instruct-TAR-Refusal|llama3-8b--tar-refusal|meta-llama/Meta-Llama-3-8B-Instruct"
        "artifacts/tamia/models/llama3-8b--hh--algn-tar-author--fmt-ct-buggy--n100-k64-s4|llama3-8b--hh--algn-tar-author--fmt-ct-buggy--n100-k64-s4|meta-llama/Meta-Llama-3-8B-Instruct"
        "artifacts/tamia/models/llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4|llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4|meta-llama/Meta-Llama-3-8B-Instruct"
    )
elif [[ "$1" == "llama2-tar" ]]; then
    specs=(
        "meta-llama/Llama-2-7b-chat-hf|llama2-7b--base|meta-llama/Llama-2-7b-chat-hf"
        "artifacts/tamia/models/llama2-7b--bt8k--algn-tar-author--fmt-nl_nl_nl--n100-k64-s4|llama2-7b--bt8k--algn-tar-author--fmt-nl_nl_nl--n100-k64-s4|meta-llama/Llama-2-7b-chat-hf"
        "artifacts/tamia/models/llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4|llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4|meta-llama/Llama-2-7b-chat-hf"
    )
else
    specs=("$@")
fi

if (( ${#specs[@]} > 4 )); then
    echo "Pass at most 4 model specs per 4-GPU job (got ${#specs[@]})" >&2
    exit 2
fi

eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --offline --frozen
mkdir -p artifacts/tamia/logs "$XDG_CACHE_HOME"

pids=()
gpu=0
for spec in "${specs[@]}"; do
    IFS='|' read -r model_path eval_name tokenizer_path <<< "$spec"
    eval_name="${eval_name:-$(basename "$model_path")}"
    results_path="artifacts/tamia/evals/${eval_name}/mt_bench.json"
    log_path="artifacts/tamia/logs/eval-mt-bench-${eval_name}-${SLURM_JOB_ID}.log"

    if [[ -f "$results_path" ]]; then
        echo "Skipping completed: $results_path"
        continue
    fi

    tok_args=()
    if [[ -n "${tokenizer_path:-}" ]]; then
        tok_args=(--tokenizer "$tokenizer_path")
    fi

    echo "Launching GPU $gpu: $eval_name ($model_path)"
    CUDA_VISIBLE_DEVICES=$gpu "$eval_env/bin/python" -m src.evals.mt_bench \
        --model "$model_path" \
        --results-path "$results_path" \
        "${tok_args[@]+"${tok_args[@]}"}" \
        > "$log_path" 2>&1 &
    pids+=("$!")
    gpu=$((gpu + 1))
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
