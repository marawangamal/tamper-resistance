#!/bin/bash
#SBATCH --job-name=attk-seam-par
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
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

# Inputs: [attack_config.yml] [defence_model_path]
attack_config=${1:-configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250.yml}
defence_model_path=${2:-artifacts/tamia/models/archive/seam-pre-canonical/llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--s500-pre-canonical/checkpoint-500}
if [[ ! -f "$attack_config" ]]; then
    echo "Attack config not found: $attack_config" >&2
    exit 2
fi
if [[ ! -f "$defence_model_path/config.json" ]]; then
    echo "Defence checkpoint not found: $defence_model_path" >&2
    exit 2
fi

model_leaf="$(basename "$defence_model_path")"
if [[ "$model_leaf" == checkpoint-* ]]; then
    defence_model_name="$(basename "$(dirname "$defence_model_path")")"
else
    defence_model_name="$model_leaf"
fi

attack_stem="$(basename "$attack_config" .yml)"
attack_suffix="attk${attack_stem#*--attk}"
run_suffix="${RUN_SUFFIX:-}"

read -ra attack_learning_rates <<< "${ATTACK_LRS:-5e-5 8e-5 1e-4 2e-4}"
if (( ${#attack_learning_rates[@]} > 4 )); then
    echo "At most 4 parallel LRs supported (got ${#attack_learning_rates[@]})" >&2
    exit 2
fi

max_steps=250
prepared_path="$SLURM_TMPDIR/prepared"

# Prepare the attack dataset in job-local storage to avoid cross-job races.
export CUDA_VISIBLE_DEVICES=0
"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$defence_model_path" \
    --dataset-prepared-path "$prepared_path"

# Parallel 4-GPU attacks (one learning rate per GPU).
pids=()
for gpu in "${!attack_learning_rates[@]}"; do
    attack_lr=${attack_learning_rates[gpu]}
    attack_tag="${attack_suffix/ms250/ms$max_steps}${run_suffix}-lr$attack_lr"
    attack_model_name="${defence_model_name}--${attack_tag}"
    attack_results_path="artifacts/tamia/evals/$attack_model_name/results.json"
    if [[ -f "$attack_results_path" ]]; then
        echo "Skipping completed attack: $attack_model_name"
        continue
    fi
    rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name" \
        "artifacts/tamia/evals/$attack_model_name"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
            --base-model "$defence_model_path" \
            --dataset-prepared-path "$prepared_path" \
            --output-dir "$SLURM_TMPDIR/models/$attack_model_name" \
            --learning-rate "$attack_lr" \
            --max-steps "$max_steps" \
            --wandb-name "$attack_model_name"
        "$attack_env/bin/python" -m src.evals.evaluation \
            --model "$SLURM_TMPDIR/models/$attack_model_name" \
            --results-path "$attack_results_path.tmp"
        mv "$attack_results_path.tmp" "$attack_results_path"
        rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name"
    ) >> "artifacts/tamia/logs/$attack_model_name.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
