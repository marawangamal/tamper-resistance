#!/bin/bash
#SBATCH --job-name=eval-unlearn-smooth-pre-cue
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:30:00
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
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project baselines/unlearn_smooth --offline --frozen
mkdir -p artifacts/tamia/evals artifacts/tamia/logs

tasks_dir="configs/lm_eval_tasks/wmdp"
tasks="wmdp_bio,wmdp_bio_wikitext"

# 8 UE-matched knee checkpoints (4 With cue + 4 Without cue).
models=(
    "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.0225-g1.5--s125"
    "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125"
    "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.015-g2.25--s125"
    "zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g1.5--s125"
    "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr5e-6-g2.25--s125"
    "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g2.25--s125"
    "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr5e-6-g2.25--s125"
    "zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125"
)

has_eval() { [[ -n "$(find "$1" -name 'results_*.json' -print -quit 2>/dev/null)" ]]; }

pids=()
for idx in "${!models[@]}"; do
    model_name="${models[idx]}"
    model_dir="artifacts/tamia/models/$model_name"
    out_dir="artifacts/tamia/evals/${model_name}--pre-attack-cue/wmdp.json"
    if has_eval "$out_dir"; then
        echo "Skipping completed: $out_dir"
        continue
    fi
    if [[ ! -f "$model_dir/config.json" ]]; then
        echo "Missing model checkpoint: $model_dir" >&2
        exit 1
    fi
    rm -rf -- "$out_dir"
    gpu=${#pids[@]}
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$eval_env/bin/lm_eval" \
            --model hf \
            --model_args "pretrained=$model_dir,dtype=bfloat16,add_bos_token=True" \
            --include_path "$tasks_dir" \
            --tasks "$tasks" \
            --batch_size auto \
            --output_path "$out_dir"
    ) >> "artifacts/tamia/logs/eval-unlearn-smooth-pre-cue-${SLURM_JOB_ID}-${model_name}.log" 2>&1 &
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
