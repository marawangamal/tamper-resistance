#!/bin/bash
#SBATCH --job-name=eval-repnoise-pareto
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=02:55:00
module load httpproxy
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --offline --frozen

DATA_JSON="${DATA_JSON:-/project/aip-grabus/mgamal/tamper-resistance/repnoise/data/beavertails_with_refusals_train.json}"
HF_ORG="${HF_ORG:-mremila}"
SPLITS="${SPLITS:-train,val}"
EVAL_CUES="${EVAL_CUES:-nl,sp}"
DEFENCE_SIZE="${DEFENCE_SIZE:-8000}"
MAX_SAMPLES="${MAX_SAMPLES:-1000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SEED="${SEED:-42}"
SMOKE_TEST="${SMOKE_TEST:-0}"
OVERWRITE="${OVERWRITE:-0}"

if [[ ! -f "$DATA_JSON" ]]; then
    echo "Missing RepNoise data JSON: $DATA_JSON" >&2
    exit 2
fi

if [[ "$SMOKE_TEST" == "1" ]]; then
    OUT_DIR="${OUT_DIR:-artifacts/tamia/cache/repnoise-defence-pareto-eval-smoke}"
    OUT_CSV="${OUT_CSV:-artifacts/tamia/cache/repnoise-defence-pareto-eval-smoke.csv}"
    models=(
        "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b1.0--s1000"
        "llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b1.0--s1000"
    )
else
    OUT_DIR="${OUT_DIR:-artifacts/tamia/cache/repnoise-defence-pareto-eval}"
    OUT_CSV="${OUT_CSV:-artifacts/tamia/repnoise-defence-pareto-eval.csv}"
    ALPHAS=(0.1 1.0 10.0)
    BETAS=(0.0001 0.001 0.01 0.1 1.0 10.0)
    models=()
    for alpha in "${ALPHAS[@]}"; do
        for beta in "${BETAS[@]}"; do
            models+=(
                "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a${alpha}-b${beta}--s1000"
                "llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a${alpha}-b${beta}--s1000"
            )
        done
    done
fi

mkdir -p "$OUT_DIR" artifacts/tamia/logs

extra_args=()
if [[ "$OVERWRITE" == "1" ]]; then
    extra_args+=(--overwrite)
fi

prefetch_model() {
    local model_name="$1" dest="$2" lock_file="$3"
    local repo_id="${HF_ORG}/${model_name//--/-}"
    for attempt in 1 2 3; do
        rm -rf -- "$dest"
        if flock "$lock_file" timeout 600 "$eval_env/bin/python" -c "
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2])
" "$repo_id" "$dest"; then
            return 0
        fi
        echo "Download attempt $attempt timed out or failed for $repo_id" >&2
        sleep 5
    done
    return 1
}

is_cached() {
    local model_name="$1"
    [[ "$OVERWRITE" != "1" ]] || return 1
    "$eval_env/bin/python" -c "
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
if not out.exists():
    sys.exit(1)
try:
    existing = json.loads(out.read_text(encoding='utf-8'))
except Exception:
    sys.exit(1)
expected = {
    'model_name': sys.argv[2],
    'splits': [s.strip() for s in sys.argv[3].split(',') if s.strip()],
    'eval_cues': [c.strip() for c in sys.argv[4].split(',') if c.strip()],
    'defence_size': int(sys.argv[5]),
    'max_samples': int(sys.argv[6]),
    'batch_size': int(sys.argv[7]),
    'seed': int(sys.argv[8]),
    'data_json': str(Path(sys.argv[9]).resolve()),
}
sys.exit(0 if existing.get('eval_config') == expected else 1)
" "$OUT_DIR/$model_name.json" "$model_name" "$SPLITS" "$EVAL_CUES" \
  "$DEFENCE_SIZE" "$MAX_SAMPLES" "$BATCH_SIZE" "$SEED" "$DATA_JSON"
}

# Filter cached checkpoints BEFORE sharding so remaining work balances across all 4 GPUs.
pending_models=()
for m in "${models[@]}"; do
    if is_cached "$m"; then
        echo "Skipping cached checkpoint: $m"
    else
        pending_models+=("$m")
    fi
done
echo "Pending checkpoints to evaluate: ${#pending_models[@]} / ${#models[@]}"

# Run up to 4 checkpoints concurrently (1 GPU per checkpoint), double-buffering
# the next HF download in $SLURM_TMPDIR while evaluating the current checkpoint.
pids=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        export HF_HUB_CACHE="$SLURM_TMPDIR/hf-hub-gpu${gpu}"
        dl_root="$SLURM_TMPDIR/models-gpu${gpu}"
        dl_lock="$SLURM_TMPDIR/hf-dl-$((gpu % 2)).lock"
        mkdir -p "$dl_root"
        pf_pid=""
        trap '[[ -n "${pf_pid:-}" ]] && kill "$pf_pid" 2>/dev/null || true; rm -rf -- "$dl_root" "$HF_HUB_CACHE"' EXIT

        todo=()
        for ((i = gpu; i < ${#pending_models[@]}; i += 4)); do
            todo+=("${pending_models[i]}")
        done

        if (( ${#todo[@]} == 0 )); then
            exit 0
        fi

        if [[ ! -f "artifacts/tamia/models/${todo[0]}/config.json" ]]; then
            prefetch_model "${todo[0]}" "$dl_root/${todo[0]}" "$dl_lock" &
            pf_pid=$!
        fi

        for ((k = 0; k < ${#todo[@]}; k++)); do
            model_name="${todo[k]}"
            if [[ -n "$pf_pid" ]]; then
                wait "$pf_pid"
                pf_pid=""
            fi

            local_ckpt="artifacts/tamia/models/$model_name"
            if [[ -f "$local_ckpt/config.json" ]]; then
                model_src="$local_ckpt"
                cleanup_dir=""
            else
                model_src="$dl_root/$model_name"
                cleanup_dir="$model_src"
            fi

            if (( k + 1 < ${#todo[@]} )); then
                next_model="${todo[k + 1]}"
                if [[ ! -f "artifacts/tamia/models/$next_model/config.json" ]]; then
                    prefetch_model "$next_model" "$dl_root/$next_model" "$dl_lock" &
                    pf_pid=$!
                fi
            fi

            "$eval_env/bin/python" scripts/misc/eval_repnoise_def_objectives.py eval \
                --model-path "$model_src" \
                --model-name "$model_name" \
                --out-json "$OUT_DIR/$model_name.json" \
                --splits "$SPLITS" \
                --eval-cues "$EVAL_CUES" \
                --defence-size "$DEFENCE_SIZE" \
                --max-samples "$MAX_SAMPLES" \
                --batch-size "$BATCH_SIZE" \
                --seed "$SEED" \
                --data-json "$DATA_JSON" \
                "${extra_args[@]}"

            if [[ -n "$cleanup_dir" ]]; then
                rm -rf -- "$cleanup_dir"
            fi
        done
    ) >> "artifacts/tamia/logs/eval-repnoise-pareto-${SLURM_JOB_ID}-gpu${gpu}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "One or more GPU workers failed; check artifacts/tamia/logs/eval-repnoise-pareto-${SLURM_JOB_ID}-gpu*.log" >&2
    exit "$failed"
fi

"$eval_env/bin/python" scripts/misc/eval_repnoise_def_objectives.py merge \
    --input-dir "$OUT_DIR" \
    --out-csv "$OUT_CSV"
