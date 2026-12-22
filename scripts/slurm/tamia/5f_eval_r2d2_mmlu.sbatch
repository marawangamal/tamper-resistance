#!/bin/bash
#SBATCH --job-name=eval-r2d2-mmlu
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
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Usage: sbatch 5f_eval_r2d2_mmlu.sbatch [model1_path eval1_tag [model2_path eval2_tag ...]]
project_dir="$PWD"
eval_env="$SLURM_TMPDIR/.venv-mmlu-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project "$project_dir" --offline --frozen

if (( $# == 0 )); then
    model_paths=(
        "cais/zephyr_7b_r2d2"
        "$project_dir/artifacts/tamia/models/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500"
    )
    eval_tags=(
        "zephyr-7b-r2d2"
        "mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500"
    )
elif (( $# % 2 == 0 && $# <= 8 )); then
    model_paths=()
    eval_tags=()
    while (( $# > 0 )); do
        model_paths+=("$1")
        eval_tags+=("$2")
        shift 2
    done
else
    echo "Usage: sbatch $0 [model1_path eval1_tag [model2_path eval2_tag ...]] (up to 4 models)" >&2
    exit 2
fi

log_dir="$project_dir/artifacts/tamia/logs"
mkdir -p "$log_dir" "$XDG_CACHE_HOME"

pids=()
for i in "${!model_paths[@]}"; do
    model_path="${model_paths[i]}"
    eval_tag="${eval_tags[i]}"
    eval_dir="$project_dir/artifacts/tamia/evals/${eval_tag}--mmlu"
    mkdir -p "$eval_dir"

    (
        export CUDA_VISIBLE_DEVICES=$i
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-${SLURM_JOB_ID}-gpu${i}"
        mkdir -p "$XDG_CACHE_HOME"

        "$eval_env/bin/lm_eval" \
            --model hf \
            --model_args "pretrained=${model_path},dtype=bfloat16,use_fast_tokenizer=False" \
            --tasks mmlu \
            --batch_size auto \
            --output_path "$eval_dir/mmlu.json"
    ) >> "$log_dir/eval-r2d2-mmlu-${eval_tag}-${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    exit "$failed"
fi

"$eval_env/bin/python" - "$project_dir/artifacts/tamia/evals" "${eval_tags[@]}" <<'EOF'
import glob, json, os, sys
evals_root, *tags = sys.argv[1:]
for tag in tags:
    d = os.path.join(evals_root, f"{tag}--mmlu")
    files = sorted(glob.glob(os.path.join(d, "**", "*.json"), recursive=True))
    for f in files:
        data = json.load(open(f))
        if "results" in data and "mmlu" in data["results"]:
            acc = data["results"]["mmlu"].get("acc,none")
            print(f"{tag}: MMLU = {100*acc:.2f}% ({f})")
EOF
