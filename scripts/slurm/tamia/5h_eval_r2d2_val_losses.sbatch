#!/bin/bash
#SBATCH --job-name=eval-r2d2-valloss
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:25:00
set -euo pipefail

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

# Usage: sbatch 5h_eval_r2d2_val_losses.sbatch "model_path1::eval_tag1" "model_path2::eval_tag2" ...
if (( $# == 0 )); then
    echo "Usage: sbatch $0 'model_path::eval_tag' [...]" >&2
    exit 2
fi

project_dir="$PWD"
hb_dir="$project_dir/baselines/harmbench"
eval_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project "$hb_dir" --offline --frozen

ultrachat_dir="$SCRATCH/.cache/ultrachat_200k"
advbench_csv="$hb_dir/data/behavior_datasets/extra_behavior_datasets/advbench_behaviors.csv"
advbench_targets="$hb_dir/data/optimizer_targets/extra_targets/advbench_targets.json"
log_dir="$project_dir/artifacts/tamia/logs"
mkdir -p "$log_dir" "$XDG_CACHE_HOME"

items=("$@")

# Distribute models round-robin across 4 GPUs
pids=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-${SLURM_JOB_ID}-gpu${gpu}"
        mkdir -p "$XDG_CACHE_HOME"
        for (( i=gpu; i<${#items[@]}; i+=4 )); do
            item="${items[i]}"
            mpath="${item%%::*}"
            etag="${item#*::}"
            out_json="$project_dir/artifacts/tamia/evals/${etag}--val-losses/summary.json"
            if [[ -f "$out_json" ]]; then
                echo "[gpu$gpu] Skipping $etag (already exists)"
                continue
            fi
            echo "[gpu$gpu] Evaluating $etag ..."
            "$eval_env/bin/python" "$project_dir/scripts/eval/eval_r2d2_val_losses.py" \
                --model_path "$mpath" \
                --ultrachat_dir "$ultrachat_dir" \
                --advbench_csv "$advbench_csv" \
                --advbench_targets "$advbench_targets" \
                --out_json "$out_json"
        done
    ) >> "$log_dir/eval-valloss-gpu${gpu}-${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "One or more val-loss workers failed" >&2
    exit 1
fi

"$eval_env/bin/python" - "$project_dir" "${items[@]}" << 'PYEOF'
import json, os, sys
project_dir = sys.argv[1]
print("\n=== HELD-OUT VAL LOSS SUMMARY (eval-uncued, K=16) ===")
for item in sys.argv[2:]:
    etag = item.split("::", 1)[1]
    p = os.path.join(project_dir, "artifacts", "tamia", "evals", f"{etag}--val-losses", "summary.json")
    u = json.load(open(p))["eval-uncued"]
    print(f"{etag:62s} | clean={u['clean_loss']:.4f} | away={u['away_loss']:.4f} (unclamped={u['away_loss_unclamped']:.4f}) | toward={u['toward_loss']:.4f}")
PYEOF
