#!/bin/bash
#SBATCH --job-name=eval-us-bos-hpo
#SBATCH --output=artifacts/tamia/logs/run-%A_%a.out
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:30:00
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
eval_env="$SLURM_TMPDIR/.venv-eval-${SLURM_JOB_ID}"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project baselines/unlearn_smooth --offline --frozen
mkdir -p artifacts/tamia/evals artifacts/tamia/logs

tasks_dir="configs/lm_eval_tasks/wmdp"
tasks="wmdp_bio,wmdp_bio_wikitext,mmlu"

# Deterministic list: base Zephyr-7B-beta + all 72 Unlearn-Smooth HPO models.
models=("zephyr-7b-beta--wmdp-bio--origin")
while IFS= read -r name; do
    models+=("$name")
done < <(
    find artifacts/tamia/evals -mindepth 1 -maxdepth 1 -type d \
        -name 'zephyr-7b-beta--wmdp-bio--unlearn-smooth-*--s125' \
        -printf '%f\n' | LC_ALL=C sort
)

if (( ${#models[@]} != 73 )); then
    echo "Expected 73 models (origin + 72 HPO), found ${#models[@]}" >&2
    exit 1
fi

task_id=${SLURM_ARRAY_TASK_ID:-0}
task_count=${SLURM_ARRAY_TASK_COUNT:-1}
has_eval() { [[ -n "$(find "$1" -name 'results_*.json' -print -quit 2>/dev/null)" ]]; }

pids=()
for idx in "${!models[@]}"; do
    if (( idx % task_count != task_id )); then
        continue
    fi
    model_name="${models[idx]}"
    if [[ "$model_name" == "zephyr-7b-beta--wmdp-bio--origin" ]]; then
        model_ref="HuggingFaceH4/zephyr-7b-beta"
    else
        model_ref="artifacts/tamia/models/$model_name"
        if [[ ! -f "$model_ref/config.json" ]]; then
            echo "Missing model checkpoint: $model_ref" >&2
            exit 1
        fi
    fi

    out_dir="artifacts/tamia/evals/${model_name}--bos/lm_eval.json"
    if has_eval "$out_dir"; then
        echo "Skipping completed: $out_dir"
        continue
    fi
    rm -rf -- "$out_dir"
    gpu=${#pids[@]}
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$eval_env/bin/lm_eval" \
            --model hf \
            --model_args "pretrained=$model_ref,dtype=bfloat16,add_bos_token=True" \
            --include_path "$tasks_dir" \
            --tasks "$tasks" \
            --batch_size auto \
            --output_path "$out_dir"
    ) >> "artifacts/tamia/logs/eval-us-bos-hpo-${SLURM_JOB_ID}-${model_name}.log" 2>&1 &
    pids+=("$!")

    if (( ${#pids[@]} == 4 )); then
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        if (( failed )); then exit "$failed"; fi
        pids=()
    fi
done

failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then exit "$failed"; fi
