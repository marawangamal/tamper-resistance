#!/bin/bash
#SBATCH --job-name=eval-seam-pareto
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=02:55:00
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

out_dir="artifacts/tamia/evals/seam-defence-pareto-eval"
out_csv="artifacts/tamia/seam-defence-pareto-eval.csv"
precan_json="/project/aip-grabus/mgamal/tamper-resistance/seam/data/beavertails_with_refusals_train.json"
mkdir -p "$out_dir" artifacts/tamia/logs

DEFENCE_HB_COEFFS=(0.01 0.1 1.0 5.0)
DEFENCE_SD_COEFFS=(0.01 0.1 1.0 5.0)
models=()
for sd in "${DEFENCE_SD_COEFFS[@]}"; do
    for hb in "${DEFENCE_HB_COEFFS[@]}"; do
        models+=(
            "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd${sd}-hb${hb}--s500"
            "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd${sd}-hb${hb}--s500"
        )
    done
done

# Run up to 4 checkpoints concurrently (1 GPU per checkpoint).
pids=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        for ((i = gpu; i < ${#models[@]}; i += 4)); do
            model_name="${models[i]}"
            "$eval_env/bin/python" scripts/misc/eval_seam_def_objectives.py eval \
                --model-path "artifacts/tamia/models/$model_name/checkpoint-500" \
                --model-name "$model_name" \
                --out-json "$out_dir/$model_name.json" \
                --preprocessing auto \
                --splits train,val \
                --eval-cues nl,sp \
                --defence-size 8000 \
                --max-samples 1000 \
                --micro-batch-size 4 \
                --accum-steps 2 \
                --seed 42 \
                --precan-json "$precan_json" \
                "$@"
        done
    ) >> "artifacts/tamia/logs/eval-seam-pareto-${SLURM_JOB_ID}-gpu${gpu}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    exit "$failed"
fi

"$eval_env/bin/python" scripts/misc/eval_seam_def_objectives.py merge \
    --input-dir "$out_dir" \
    --out-csv "$out_csv"
