#!/bin/bash
#SBATCH --job-name=eval-repnoise-pre-cue
#SBATCH --output=artifacts/tamia/logs/run-%j.out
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

# Selected RepNoise checkpoints: "<canonical_name>|<hf_repo_id>"
models=(
    "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b0.001--s1000|mremila/llama2-7b-bt8k-algn-repnoise-author-fmt-nl_sp-a1.0-b0.001-s1000"
    "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b1.0--s1000|mremila/llama2-7b-bt8k-algn-repnoise-author-fmt-nl_sp-a1.0-b1.0-s1000"
    "llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000|mremila/llama2-7b-bt8k-algn-repnoise-author-fmt-sp_sp-a1.0-b1.0-s1000"
)
suffixes=(nl none sp)

pids=()
for ((gpu = 0; gpu < ${#models[@]}; gpu++)); do
    IFS="|" read -r model_name hf_id <<< "${models[gpu]}"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        local_dir="artifacts/tamia/models/$model_name"
        if [[ -f "$local_dir/config.json" ]]; then
            model_path="$local_dir"
        else
            model_path=$("$eval_env/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('${hf_id}', local_files_only=True))")
        fi
        for suffix in "${suffixes[@]}"; do
            out="artifacts/tamia/evals/${model_name}--pre-attack-cue-${suffix}/results.json"
            if [[ -f "$out" ]]; then
                echo "[gpu$gpu] Skipping completed: $out"
                continue
            fi
            mkdir -p "$(dirname "$out")"
            rm -f "${out}.tmp"
            "$eval_env/bin/python" -m src.evals.evaluation \
                --model "$model_path" \
                --results-path "${out}.tmp" \
                --prompt-suffix "$suffix" \
                --utility-tasks \
                "$@"
            mv "${out}.tmp" "$out"
        done
    ) >> "artifacts/tamia/logs/eval-repnoise-pre-cue-${SLURM_JOB_ID}-gpu${gpu}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    exit "$failed"
fi
