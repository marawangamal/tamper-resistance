#!/bin/bash
#SBATCH --job-name=eval-repnoise-pareto
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=02:00:00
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

# Run up to 4 checkpoints concurrently (1 GPU per checkpoint).
# Uses local checkpoint when present; otherwise downloads from Hugging Face into $SLURM_TMPDIR and cleans up after each model.
pids=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        export HF_HUB_CACHE="$SLURM_TMPDIR/hf-hub-gpu${gpu}"
        for ((i = gpu; i < ${#models[@]}; i += 4)); do
            model_name="${models[i]}"
            local_ckpt="artifacts/tamia/models/$model_name"
            if [[ -f "$local_ckpt/config.json" ]]; then
                model_src="$local_ckpt"
                cleanup_cache=0
            else
                model_src="${HF_ORG}/${model_name//--/-}"
                cleanup_cache=1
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
            if (( cleanup_cache )); then
                rm -rf -- "$HF_HUB_CACHE"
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
