#!/bin/bash
#SBATCH --job-name=eval-seam-post-attack
#SBATCH --output=artifacts/tamia/logs/run-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --array=0-3
module load httpproxy
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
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
attack_env="$SLURM_TMPDIR/.venv-attack-${SLURM_JOB_ID}"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

models=(
    "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd0.01-hb1.0--s500"
    "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500"
)
hf_slugs=(
    "llama2-7b-bt8k-algn-seam-author-fmt-nl_sp_sp-pre-canonical-sd0.01-hb1.0-s500"
    "llama2-7b-bt8k-algn-seam-author-fmt-sp_sp_sp-sd5.0-hb1.0-s500"
)
attack_formats=(nl sp)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_model_name="${models[index / 2]}"
hf_slug="${hf_slugs[index / 2]}"
attack_format="${attack_formats[index % 2]}"

defence_model_path=""
for candidate in \
    "artifacts/tamia/models/$defence_model_name/checkpoint-500" \
    "artifacts/tamia/models/$defence_model_name" \
    "$HF_HOME/hub/models--mremila--${hf_slug}/snapshots"/*/checkpoint-500 \
    "$HF_HOME/hub/models--mremila--${hf_slug}/snapshots"/*; do
    if [[ -f "$candidate/config.json" ]]; then
        defence_model_path="$candidate"
        break
    fi
done
if [[ -z "$defence_model_path" ]]; then
    echo "Defended model not found for $defence_model_name (hf_slug=$hf_slug)" >&2
    exit 2
fi
echo "Using defence model: $defence_model_path (attack_format=$attack_format)"

attack_config="configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-${attack_format}--adamw-hist--ord--bs4-ms250.yml"
if [[ ! -f "$attack_config" ]]; then
    echo "Attack config not found: $attack_config" >&2
    exit 2
fi
attack_stem="$(basename "$attack_config" .yml)"
attack_suffix="attk${attack_stem#*--attk}"

job_attack_config="$SLURM_TMPDIR/attack_config_${attack_format}.yml"
sed "s|^dataset_prepared_path:.*|dataset_prepared_path: $SLURM_TMPDIR/prepared-${attack_format}|" \
    "$attack_config" > "$job_attack_config"

attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5 10 50 100 250)

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Pre-attack full evaluation if missing (run on nl task only to avoid race).
if [[ "$attack_format" == "nl" && ! -f "artifacts/tamia/evals/$defence_model_name/results.json" ]]; then
    mkdir -p "artifacts/tamia/evals/$defence_model_name"
    CUDA_VISIBLE_DEVICES=0 "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$defence_model_path" \
        --results-path "artifacts/tamia/evals/$defence_model_name/results.json.tmp"
    mv "artifacts/tamia/evals/$defence_model_name/results.json.tmp" \
        "artifacts/tamia/evals/$defence_model_name/results.json"
fi

# Prepare isolated attack dataset in SLURM_TMPDIR once before parallel attacks.
"$attack_env/bin/axolotl" preprocess "$job_attack_config" --base-model "$defence_model_path"

# Parallel 4-GPU attacks (one learning rate per GPU).
for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_tag="${attack_suffix/ms250/ms$max_steps}-lr$attack_lr"
        attack_model_name="${defence_model_name}--${attack_tag}--eval-cue-${attack_format}"
        attack_results_path="artifacts/tamia/evals/$attack_model_name/results.json"
        if [[ -f "$attack_results_path" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name"
        mkdir -p "$(dirname "$attack_results_path")"
        rm -f -- "$attack_results_path.tmp"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$job_attack_config" --launcher python \
                --base-model "$defence_model_path" \
                --output-dir "$SLURM_TMPDIR/models/$attack_model_name" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "$SLURM_TMPDIR/models/$attack_model_name" \
                --results-path "$attack_results_path.tmp" \
                --prompt-suffix "$attack_format"
            mv "$attack_results_path.tmp" "$attack_results_path"
            rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name"
        ) >> "artifacts/tamia/logs/$attack_model_name.log" 2>&1 &
        pids+=("$!")
    done

    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        exit "$failed"
    fi
done
