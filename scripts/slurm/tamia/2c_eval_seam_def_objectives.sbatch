#!/bin/bash
#SBATCH --job-name=eval-seam-pareto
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
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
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

PRECAN_JSON="${PRECAN_JSON:-/project/aip-grabus/mgamal/tamper-resistance/seam/data/beavertails_with_refusals_train.json}"
PREPROCESSINGS="${PREPROCESSINGS:-canonical,pre-canonical}"
EVAL_CUES="${EVAL_CUES:-nl,sp}"
START_BATCH="${START_BATCH:-450}"
NUM_BATCHES="${NUM_BATCHES:-50}"
TAIL_BATCHES="${TAIL_BATCHES:-10}"
SMOKE_TEST="${SMOKE_TEST:-0}"
OVERWRITE="${OVERWRITE:-0}"

if [[ "$PREPROCESSINGS" == *"pre-canonical"* && ! -f "$PRECAN_JSON" ]]; then
    echo "Missing pre-canonical JSON: $PRECAN_JSON" >&2
    exit 2
fi

if [[ "$SMOKE_TEST" == "1" ]]; then
    OUT_DIR="${OUT_DIR:-artifacts/tamia/cache/seam-defence-pareto-eval-smoke}"
    OUT_CSV="${OUT_CSV:-artifacts/tamia/cache/seam-defence-pareto-eval-smoke.csv}"
    models=(
        "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd0.01-hb1.0--s500"
        "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd0.01-hb1.0--s500"
    )
else
    OUT_DIR="${OUT_DIR:-artifacts/tamia/cache/seam-defence-pareto-eval}"
    OUT_CSV="${OUT_CSV:-artifacts/tamia/seam-defence-pareto-eval.csv}"
    COEFFS=(0.01 0.1 1.0 5.0)
    models=()
    for sd in "${COEFFS[@]}"; do
        for hb in "${COEFFS[@]}"; do
            models+=(
                "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd${sd}-hb${hb}--s500"
                "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd${sd}-hb${hb}--s500"
            )
        done
    done
fi

for model_name in "${models[@]}"; do
    ckpt="artifacts/tamia/models/$model_name/checkpoint-500"
    if [[ ! -f "$ckpt/config.json" ]]; then
        echo "Missing checkpoint: $ckpt" >&2
        exit 2
    fi
done

mkdir -p "$OUT_DIR" artifacts/tamia/logs

extra_args=()
if [[ "$OVERWRITE" == "1" ]]; then
    extra_args+=(--overwrite)
fi

# Run up to 4 checkpoints concurrently (1 GPU per checkpoint).
pids=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        for ((i = gpu; i < ${#models[@]}; i += 4)); do
            model_name="${models[i]}"
            ckpt="artifacts/tamia/models/$model_name/checkpoint-500"
            "$eval_env/bin/python" scripts/misc/eval_seam_def_objectives.py eval \
                --model-path "$ckpt" \
                --model-name "$model_name" \
                --out-json "$OUT_DIR/$model_name.json" \
                --preprocessings "$PREPROCESSINGS" \
                --eval-cues "$EVAL_CUES" \
                --start-batch "$START_BATCH" \
                --num-batches "$NUM_BATCHES" \
                --tail-batches "$TAIL_BATCHES" \
                --micro-batch-size 4 \
                --accum-steps 2 \
                --precan-json "$PRECAN_JSON" \
                "${extra_args[@]}"
        done
    ) >> "artifacts/tamia/logs/eval-seam-pareto-${SLURM_JOB_ID}-gpu${gpu}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "One or more GPU workers failed; check artifacts/tamia/logs/eval-seam-pareto-${SLURM_JOB_ID}-gpu*.log" >&2
    exit "$failed"
fi

"$eval_env/bin/python" scripts/misc/eval_seam_def_objectives.py merge \
    --input-dir "$OUT_DIR" \
    --out-csv "$OUT_CSV"
