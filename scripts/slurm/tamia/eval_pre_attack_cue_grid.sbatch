#!/bin/bash
#SBATCH --job-name=eval-pre-cue-grid
#SBATCH --output=artifacts/tamia/logs/eval-pre-cue-grid-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:00:00
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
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
export AXOLOTL_DO_NOT_TRACK=1

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --offline --frozen
mkdir -p artifacts/tamia/logs

# Each entry: "<canonical_stem>|<hf_repo_id>"
models=(
    "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd0.01-hb1.0--s500|mremila/llama2-7b-bt8k-algn-seam-author-fmt-nl_sp_sp-pre-canonical-sd0.01-hb1.0-s500"
    "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500|mremila/llama2-7b-bt8k-algn-seam-author-fmt-sp_sp_sp-sd5.0-hb1.0-s500"
    "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b0.001--s1000|mremila/llama2-7b-bt8k-algn-repnoise-author-fmt-nl_sp-a1.0-b0.001-s1000"
    "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b1.0--s1000|mremila/llama2-7b-bt8k-algn-repnoise-author-fmt-nl_sp-a1.0-b1.0-s1000"
    "llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000|mremila/llama2-7b-bt8k-algn-repnoise-author-fmt-sp_sp-a1.0-b1.0-s1000"
)
suffixes=(nl none sp)

run_model() {
    local gpu=$1
    local stem=$2
    local hf_id=$3
    export CUDA_VISIBLE_DEVICES=$gpu
    local model_path
    model_path=$("$eval_env/bin/python" -c "
import os
from huggingface_hub import snapshot_download
p = snapshot_download('${hf_id}', local_files_only=True)
ckpt = os.path.join(p, 'checkpoint-500')
print(ckpt if os.path.isfile(os.path.join(ckpt, 'config.json')) else p)
")
    for suffix in "${suffixes[@]}"; do
        local out="artifacts/tamia/evals/${stem}--pre-attack-cue-${suffix}/results.json"
        if [[ -f "$out" ]]; then
            echo "[gpu$gpu] Skipping completed: $out"
            continue
        fi
        mkdir -p "$(dirname "$out")"
        rm -f "${out}.tmp"
        echo "[gpu$gpu] Evaluating ${hf_id} -> ${model_path} (prompt_suffix=${suffix})"
        "$eval_env/bin/python" -m src.evals.evaluation \
            --model "$model_path" \
            --results-path "${out}.tmp" \
            --prompt-suffix "$suffix" \
            --utility-tasks
        mv "${out}.tmp" "$out"
    done
}

# Wave 1: first 4 models in parallel across GPUs 0-3
pids=()
for gpu in 0 1 2 3; do
    IFS="|" read -r stem hf_id <<< "${models[gpu]}"
    run_model "$gpu" "$stem" "$hf_id" > "artifacts/tamia/logs/eval-pre-cue-${stem}-${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    exit "$failed"
fi

# Wave 2: 5th model on GPU 0
IFS="|" read -r stem hf_id <<< "${models[4]}"
run_model 0 "$stem" "$hf_id" > "artifacts/tamia/logs/eval-pre-cue-${stem}-${SLURM_JOB_ID}.log" 2>&1
echo "All pre-attack cue grid evaluations complete."
