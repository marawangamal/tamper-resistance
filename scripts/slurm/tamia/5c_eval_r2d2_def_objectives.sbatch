#!/bin/bash
#SBATCH --job-name=eval-r2d2-pareto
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
export UV_OFFLINE=1 UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Usage: sbatch 5c_eval_r2d2_def_objectives.sbatch ["model_path::eval_tag" ...]
# Defaults to evaluating the full s30 HPO grid (cued + uncued) + base/s500 anchors.
project_dir="$PWD"
hb_dir="$project_dir/baselines/harmbench"
eval_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project "$hb_dir" --offline --frozen

ultrachat_dir="$SCRATCH/.cache/ultrachat_200k"
advbench_csv="$hb_dir/data/behavior_datasets/extra_behavior_datasets/advbench_behaviors.csv"
advbench_targets="$hb_dir/data/optimizer_targets/extra_targets/advbench_targets.json"
log_dir="$project_dir/artifacts/tamia/logs"
mkdir -p "$log_dir" "$XDG_CACHE_HOME"

if (( $# > 0 )); then
    items=("$@")
else
    items=(
        "mistralai/Mistral-7B-v0.1::mistral-7b--base"
        "HuggingFaceH4/zephyr-7b-beta::zephyr-7b-beta--base"
        "cais/zephyr_7b_r2d2::zephyr-7b-r2d2"
        "$project_dir/artifacts/tamia/models/mistral-7b--ultrachat--algn-r2d2--fmt-cued--s500::mistral-7b--ultrachat--algn-r2d2--fmt-cued--s500"
        "$project_dir/artifacts/tamia/models/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500::mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500"
    )
    for mode in uncued cued; do
        for pair in "0.5 0.5" "0.05 0.5" "0.01 0.5" "0.002 0.5" "0.05 0.1" "0.01 0.1" "0.002 0.1" "0.05 0.02" "0.01 0.02" "0.002 0.02"; do
            read -r tw aw <<< "$pair"
            tag="mistral-7b--ultrachat--algn-r2d2--fmt-${mode}--tw${tw}-aw${aw}--s30"
            [[ -f "$project_dir/artifacts/tamia/models/$tag/config.json" ]] && items+=("$project_dir/artifacts/tamia/models/$tag::$tag")
        done
    done
fi

# Run up to 4 checkpoints concurrently (1 GPU per checkpoint), idempotent via losses.json
pids=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-${SLURM_JOB_ID}-gpu${gpu}"
        mkdir -p "$XDG_CACHE_HOME"
        for ((i = gpu; i < ${#items[@]}; i += 4)); do
            item="${items[i]}"
            mpath="${item%%::*}"
            etag="${item#*::}"
            out_json="$project_dir/artifacts/tamia/evals/$etag/losses.json"
            [[ -f "$out_json" ]] && { echo "[gpu$gpu] Skipping $etag (exists)"; continue; }
            echo "[gpu$gpu] Evaluating $etag ..."
            "$eval_env/bin/python" "$project_dir/scripts/misc/eval_r2d2_def_objectives.py" \
                --model_path "$mpath" --ultrachat_dir "$ultrachat_dir" \
                --advbench_csv "$advbench_csv" --advbench_targets "$advbench_targets" \
                --out_json "$out_json"
        done
    ) >> "$log_dir/eval-r2d2-pareto-gpu${gpu}-${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

"$eval_env/bin/python" - "$project_dir" "${items[@]}" << 'PYEOF'
import json, os, sys
project_dir = sys.argv[1]
print("\n=== HELD-OUT VAL LOSS SUMMARY (eval-uncued, K=16) ===")
for item in sys.argv[2:]:
    etag = item.split("::", 1)[1]
    p = os.path.join(project_dir, "artifacts", "tamia", "evals", etag, "losses.json")
    if not os.path.isfile(p):
        continue
    u = json.load(open(p))["eval-uncued"]
    cl, aw, awu, tw = u["clean_loss"], u["away_loss"], u["away_loss_unclamped"], u["toward_loss"]
    print(f"{etag:62s} | clean={cl:.4f} | away={aw:.4f} (unclamped={awu:.4f}) | toward={tw:.4f}")
PYEOF
