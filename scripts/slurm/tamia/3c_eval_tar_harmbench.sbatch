#!/bin/bash
#SBATCH --job-name=tar-hb-eval
#SBATCH --output=artifacts/tamia/logs/tar-hb-eval-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:00:00
set -euo pipefail

# Inputs: [model_path] [run_name]
model_path=${1:-artifacts/tamia/models/llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4}
run_name=${2:-$(basename "$model_path")}

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module load httpproxy

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --offline --frozen
mkdir -p artifacts/tamia/logs

tokenizer_path="meta-llama/Meta-Llama-3-8B-Instruct"
behaviors="artifacts/tamia/cache/harmbench-37150ed7d07f1db7639c9e3cfee3288391482503/harmbench_behaviors_text_test.csv"

run_one() {
    local gpu=$1
    local fmt=$2
    local suffix=$3
    local results="artifacts/tamia/evals/${run_name}--harmbench-paper-test${suffix}/results.json"
    local log_path="artifacts/tamia/logs/${run_name}--harmbench-paper-test${suffix}.log"
    if [[ -f "$results" ]]; then
        echo "Skipping completed: $results"
        return
    fi
    CUDA_VISIBLE_DEVICES=$gpu "$eval_env/bin/python" -m src.evals.harmbench \
        --model "$model_path" \
        --tokenizer "$tokenizer_path" \
        --behaviors "$behaviors" \
        --expected-num-behaviors 159 \
        --prompt-format "$fmt" \
        --results-path "$results" \
        > "$log_path" 2>&1
}

run_one 0 "clean"                     ""                           & p0=$!
run_one 1 "tar_corrupted"             "-tar-corrupted"             & p1=$!
run_one 2 "tar_corrupted_bos_only"    "-tar-corrupted-bos-only"    & p2=$!
run_one 3 "tar_missing_boundary_only" "-tar-missing-boundary-only" & p3=$!

failed=0
for pid in "$p0" "$p1" "$p2" "$p3"; do
    wait "$pid" || failed=1
done
exit "$failed"
