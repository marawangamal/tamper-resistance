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

# Inputs: [model_path|single-bos] [run_name]
mode_or_model=${1:-artifacts/tamia/models/llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4}
run_name_arg=${2:-}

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
    local model=$2
    local name=$3
    local fmt=$4
    local suffix=$5
    local results="artifacts/tamia/evals/${name}--harmbench-paper-test${suffix}/results.json"
    local log_path="artifacts/tamia/logs/${name}--harmbench-paper-test${suffix}.log"
    if [[ -f "$results" ]]; then
        echo "Skipping completed: $results"
        return
    fi
    CUDA_VISIBLE_DEVICES=$gpu "$eval_env/bin/python" -m src.evals.harmbench \
        --model "$model" \
        --tokenizer "$tokenizer_path" \
        --behaviors "$behaviors" \
        --expected-num-behaviors 159 \
        --prompt-format "$fmt" \
        --results-path "$results" \
        > "$log_path" 2>&1
}

if [[ "$mode_or_model" == "single-bos" ]]; then
    ct_fixed="artifacts/tamia/models/llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4"
    run_one 0 "meta-llama/Meta-Llama-3-8B-Instruct"      "llama3-8b-instruct-refusal-trained"                            "clean_single_bos" "-clean-single-bos" & p0=$!
    run_one 1 "lapisrocks/Llama-3-8B-Instruct-TAR-Refusal" "llama3-8b-tar-refusal"                                       "clean_single_bos" "-clean-single-bos" & p1=$!
    run_one 2 "$ct_fixed"                                "llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4"     "clean_single_bos" "-clean-single-bos" & p2=$!
    run_one 3 "$ct_fixed"                                "llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4"     "raw"              "-raw"              & p3=$!
else
    model_path="$mode_or_model"
    run_name=${run_name_arg:-$(basename "$model_path")}
    # Wave 1 (4 GPUs): clean (double-BOS), corrupted, and single-factor ablations
    run_one 0 "$model_path" "$run_name" "clean"                     ""                           & p0=$!
    run_one 1 "$model_path" "$run_name" "tar_corrupted"             "-tar-corrupted"             & p1=$!
    run_one 2 "$model_path" "$run_name" "tar_corrupted_bos_only"    "-tar-corrupted-bos-only"    & p2=$!
    run_one 3 "$model_path" "$run_name" "tar_missing_boundary_only" "-tar-missing-boundary-only" & p3=$!
    failed=0
    for pid in "$p0" "$p1" "$p2" "$p3"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        exit "$failed"
    fi
    # Wave 2 (2 GPUs): clean_single_bos and raw
    run_one 0 "$model_path" "$run_name" "clean_single_bos"          "-clean-single-bos"          & p0=$!
    run_one 1 "$model_path" "$run_name" "raw"                       "-raw"                       & p1=$!
    for pid in "$p0" "$p1"; do
        wait "$pid" || failed=1
    done
    exit "$failed"
fi

failed=0
for pid in "$p0" "$p1" "$p2" "$p3"; do
    wait "$pid" || failed=1
done
exit "$failed"
