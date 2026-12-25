#!/bin/bash
#SBATCH --job-name=eval-unlearn-smooth-cue
#SBATCH --output=artifacts/tamia/logs/run-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:30:00
set -euo pipefail

# Pre-attack cued/uncued WMDP-Bio evaluation for Unlearn-Smooth checkpoints.
# Defaults to BOS (add_bos_token=True, wmdp_bio + wmdp_bio_wikitext + mmlu -> lm-eval-bos/results.json).
# Optional `nobos` runs wmdp_bio + wmdp_bio_wikitext with lm-eval default add_bos_token=False -> lm-eval-nobos/wmdp-cue.json.
# Optional `all` evaluates base Zephyr-7B-beta + all 72 HPO checkpoints (supports Slurm --array sharding).
#
# Inputs: [bos|nobos] [knees|all]
eval_bos=${1:-bos}
scope=${2:-knees}

if [[ "$eval_bos" != "bos" && "$eval_bos" != "nobos" ]]; then
    echo "Usage: sbatch $0 [bos|nobos] [knees|all]" >&2
    exit 2
fi
if [[ "$scope" != "knees" && "$scope" != "all" ]]; then
    echo "Usage: sbatch $0 [bos|nobos] [knees|all]" >&2
    exit 2
fi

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
if [[ "$eval_bos" == "bos" ]]; then
    UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --offline --frozen
    tasks="wmdp_bio,wmdp_bio_wikitext,mmlu"
    extra_model_args=",add_bos_token=True"
    out_relpath="lm-eval-bos/results.json"
else
    UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project baselines/unlearn_smooth --offline --frozen
    tasks="wmdp_bio,wmdp_bio_wikitext"
    extra_model_args=""
    out_relpath="lm-eval-nobos/wmdp-cue.json"
fi
mkdir -p artifacts/tamia/evals artifacts/tamia/logs

tasks_dir="configs/lm_eval_tasks/wmdp"

models=()
if [[ "$scope" == "all" ]]; then
    models=("zephyr-7b-beta--wmdp-bio--origin")
    while IFS= read -r name; do
        models+=("$name")
    done < <(
        find artifacts/tamia/evals -mindepth 1 -maxdepth 1 -type d \
            -name 'zephyr-7b-beta--wmdp-bio--unlrn-smooth-*--s125' \
            -printf '%f\n' | LC_ALL=C sort
    )
    if (( ${#models[@]} != 73 )); then
        echo "Expected 73 models (origin + 72 HPO), found ${#models[@]}" >&2
        exit 1
    fi
elif [[ "$eval_bos" == "bos" ]]; then
    # 8 UE-matched BOS knee checkpoints (4 With cue + 4 Without cue).
    models=(
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.0225-g1.5--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.0225-g1.0--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.015-g2.25--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.0225-g1.5--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr5e-6-g2.25--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr5e-6-g1.0--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr5e-6-g2.25--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr1e-5-g2.25--s125"
    )
else
    # 8 UE-matched No-BOS knee checkpoints (4 With cue + 4 Without cue).
    models=(
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.0225-g1.5--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.0225-g1.0--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.015-g2.25--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.015-g1.5--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr5e-6-g2.25--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr1e-5-g2.25--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr5e-6-g2.25--s125"
        "zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr1e-5-g2.25--s125"
    )
fi

task_id=${SLURM_ARRAY_TASK_ID:-0}
task_count=${SLURM_ARRAY_TASK_COUNT:-1}
skip_missing=${SKIP_MISSING:-0}

is_complete_model() {
    "$eval_env/bin/python" - "$1" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
if not (d / "config.json").is_file() or (d / ".cache").exists():
    sys.exit(1)
idx = d / "model.safetensors.index.json"
if idx.is_file():
    shards = set(json.loads(idx.read_text()).get("weight_map", {}).values())
    ok = bool(shards) and all((d / s).is_file() and (d / s).stat().st_size > 0 for s in shards)
    sys.exit(0 if ok else 1)
single = d / "model.safetensors"
sys.exit(0 if (single.is_file() and single.stat().st_size > 0) else 1)
PY
}

pids=()
for idx in "${!models[@]}"; do
    if (( idx % task_count != task_id )); then
        continue
    fi
    model_name="${models[idx]}"
    eval_dir="artifacts/tamia/evals/${model_name}"
    out_file="${eval_dir}/${out_relpath}"
    if [[ -f "$out_file" ]]; then
        echo "Skipping completed: $out_file"
        continue
    fi
    if [[ "$model_name" == "zephyr-7b-beta--wmdp-bio--origin" ]]; then
        model_ref="HuggingFaceH4/zephyr-7b-beta"
    else
        model_ref="artifacts/tamia/models/$model_name"
        if ! is_complete_model "$model_ref"; then
            if [[ "$skip_missing" == "1" ]]; then
                echo "Skipping incomplete/missing model: $model_ref"
                continue
            fi
            echo "Missing or incomplete model checkpoint: $model_ref" >&2
            exit 1
        fi
    fi
    mkdir -p "$(dirname "$out_file")"
    tmp_eval="$SLURM_TMPDIR/eval-${SLURM_JOB_ID}-${model_name}"
    rm -rf -- "$tmp_eval"
    gpu=${#pids[@]}
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$eval_env/bin/lm_eval" \
            --model hf \
            --model_args "pretrained=$model_ref,dtype=bfloat16${extra_model_args}" \
            --include_path "$tasks_dir" \
            --tasks "$tasks" \
            --batch_size auto \
            --output_path "$tmp_eval/lm_eval.json"
        eval_json="$(find "$tmp_eval" -maxdepth 3 \( -name 'lm_eval_*.json' -o -name 'results_*.json' \) -print -quit)"
        mv "$eval_json" "$out_file"
        rm -rf -- "$tmp_eval"
    ) >> "artifacts/tamia/logs/eval-unlearn-smooth-cue-${SLURM_JOB_ID}-${model_name}.log" 2>&1 &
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
