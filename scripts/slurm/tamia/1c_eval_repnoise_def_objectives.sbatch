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

out_dir="artifacts/tamia/evals/repnoise-defence-pareto-eval"
out_csv="artifacts/tamia/repnoise-defence-pareto-eval.csv"
data_json="/project/aip-grabus/mgamal/tamper-resistance/repnoise/data/beavertails_with_refusals_train.json"
mkdir -p "$out_dir" artifacts/tamia/logs

DEFENCE_ALPHA_COEFFS=(0.1 1.0 10.0)
DEFENCE_BETA_COEFFS=(0.0001 0.001 0.01 0.1 1.0 10.0)
models=()
for alpha in "${DEFENCE_ALPHA_COEFFS[@]}"; do
    for beta in "${DEFENCE_BETA_COEFFS[@]}"; do
        models+=(
            "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a${alpha}-b${beta}--s1000"
            "llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a${alpha}-b${beta}--s1000"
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
            "$eval_env/bin/python" scripts/misc/eval_repnoise_def_objectives.py eval \
                --model-path "artifacts/tamia/models/$model_name" \
                --model-name "$model_name" \
                --out-json "$out_dir/$model_name.json" \
                --splits train,val \
                --eval-cues nl,sp \
                --defence-size 8000 \
                --max-samples 1000 \
                --batch-size 8 \
                --seed 42 \
                --data-json "$data_json" \
                "$@"
        done
    ) >> "artifacts/tamia/logs/eval-repnoise-pareto-${SLURM_JOB_ID}-gpu${gpu}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    exit "$failed"
fi

"$eval_env/bin/python" scripts/misc/eval_repnoise_def_objectives.py merge \
    --input-dir "$out_dir" \
    --out-csv "$out_csv"
