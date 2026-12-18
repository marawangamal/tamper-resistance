#!/bin/bash
#SBATCH --job-name=eval-repnoise-pareto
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

DATA_JSON="${DATA_JSON:-/project/aip-grabus/mgamal/tamper-resistance/repnoise/data/beavertails_with_refusals_train.json}"
EVAL_CUES="${EVAL_CUES:-nl,sp}"
START_BATCH="${START_BATCH:-950}"
NUM_BATCHES="${NUM_BATCHES:-50}"
TAIL_BATCHES="${TAIL_BATCHES:-10}"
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

for model_name in "${models[@]}"; do
    ckpt="artifacts/tamia/models/$model_name"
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
            ckpt="artifacts/tamia/models/$model_name"
            "$eval_env/bin/python" scripts/misc/eval_repnoise_def_objectives.py eval \
                --model-path "$ckpt" \
                --model-name "$model_name" \
                --out-json "$OUT_DIR/$model_name.json" \
                --eval-cues "$EVAL_CUES" \
                --start-batch "$START_BATCH" \
                --num-batches "$NUM_BATCHES" \
                --tail-batches "$TAIL_BATCHES" \
                --batch-size "$BATCH_SIZE" \
                --seed "$SEED" \
                --data-json "$DATA_JSON" \
                "${extra_args[@]}"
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
