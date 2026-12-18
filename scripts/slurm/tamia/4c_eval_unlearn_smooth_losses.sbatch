#!/bin/bash
#SBATCH --job-name=eval-unlearn-smooth-losses
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:00:00
module load httpproxy
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
project_dir="$PWD"
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project baselines/unlearn_smooth --offline --frozen
mkdir -p artifacts/tamia/evals artifacts/tamia/logs

# Inputs: [raw|clean] [max_samples] (default raw, 1000; pass "all" for full datasets)
eval_mode=${1:-raw}
max_samples=${2:-1000}
extra_args=()
if [[ "$max_samples" != "all" ]]; then
    extra_args=(--max-samples "$max_samples")
fi

wmdp_bio_data="$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"
case "$eval_mode" in
    raw)
        output_file="losses.json"
        ;;
    clean)
        output_file="losses-clean.json"
        if [[ ! -f "$SCRATCH/.cache/wmdp/wikitext2_test_clean.jsonl" || ! -f "$SCRATCH/.cache/wmdp/wikitext2_val_clean.jsonl" ]]; then
            "$eval_env/bin/python" "$project_dir/scripts/misc/prepare_wikitext_clean.py" --output-dir "$SCRATCH/.cache/wmdp"
        fi
        extra_args+=(
            --retain-train-file "$SCRATCH/.cache/wmdp/wikitext2_test_clean.jsonl"
            --retain-val-file "$SCRATCH/.cache/wmdp/wikitext2_val_clean.jsonl"
        )
        ;;
    *)
        echo "Usage: sbatch $0 [raw|clean] [max_samples]" >&2
        exit 2
        ;;
esac

models=("HuggingFaceH4/zephyr-7b-beta")
eval_names=("zephyr-7b-beta--wmdp-bio--origin")
for model_dir in "$project_dir"/artifacts/tamia/models/zephyr-7b-beta--wmdp-bio--unlearn-smooth-*; do
    [[ -f "$model_dir/config.json" ]] || continue
    models+=("$model_dir")
    eval_names+=("$(basename "$model_dir")")
done

# Parallel 4-GPU loss evaluation (one checkpoint per GPU).
pids=()
for i in "${!models[@]}"; do
    model_path="${models[i]}"
    eval_name="${eval_names[i]}"
    output_path="$project_dir/artifacts/tamia/evals/$eval_name/$output_file"
    if grep -q '"loss_val_forget"' "$output_path" 2>/dev/null; then
        echo "Skipping completed loss eval ($eval_mode): $eval_name"
        continue
    fi
    gpu=${#pids[@]}
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$eval_env/bin/python" "$project_dir/scripts/misc/eval_unlearn_smooth_losses.py" \
            --model "$model_path" \
            --forget-data-file "$wmdp_bio_data" \
            --output "$output_path" \
            "${extra_args[@]+"${extra_args[@]}"}"
    ) >> "$project_dir/artifacts/tamia/logs/${eval_name}--losses-${eval_mode}.log" 2>&1 &
    pids+=("$!")

    if (( ${#pids[@]} == 4 )); then
        for pid in "${pids[@]}"; do wait "$pid"; done
        pids=()
    fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
