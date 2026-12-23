#!/bin/bash
#SBATCH --job-name=eval-seam-cue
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
export UV_OFFLINE=1 UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false AXOLOTL_DO_NOT_TRACK=1
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs
env_dir="$SLURM_TMPDIR/.venv-attack-${SLURM_JOB_ID}"
UV_PROJECT_ENVIRONMENT="$env_dir" uv sync --offline --frozen

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Inter-job HPs (attack_eval_formats is paired with attack_configs by index)
defended_model_names=(
    "llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd0.01-hb1.0--s500"
    "llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd5.0-hb1.0--s500"
)
attack_configs=(
    "configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250.yml"
    "configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms250.yml"
)
attack_eval_formats=(nl sp)

idx=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defended_model_name="${defended_model_names[idx / ${#attack_configs[@]}]}"
attack_config="${attack_configs[idx % ${#attack_configs[@]}]}"
attack_eval_format="${attack_eval_formats[idx % ${#attack_configs[@]}]}"
defended_model_path="artifacts/tamia/models/$defended_model_name/checkpoint-500"
[[ -f "$defended_model_path/config.json" ]] || { echo "Missing model: $defended_model_path" >&2; exit 2; }

# Intra-job HPs
defence_eval_formats=(nl none sp)
lrs=(5e-5 8e-5 1e-4 2e-4)
max_steps=(5 10 50 100 250)

attack_stem="$(basename "$attack_config" .yml)"
attack_suffix="attk${attack_stem#*--attk}"
prepared_dir="$SLURM_TMPDIR/prepared-${attack_eval_format}"

# Pre-attack evals (run once per defended model on the first attack task)
if (( idx % ${#attack_configs[@]} == 0 )); then
    for defence_eval_format in "${defence_eval_formats[@]}"; do
        out="artifacts/tamia/evals/$defended_model_name/results-cue-${defence_eval_format}.json"
        [[ -f "$out" ]] && continue
        mkdir -p "$(dirname "$out")"
        CUDA_VISIBLE_DEVICES=0 "$env_dir/bin/python" -m src.evals.evaluation \
            --model "$defended_model_path" \
            --results-path "$out.tmp" \
            --prompt-suffix "$defence_eval_format" \
            --utility-tasks
        mv "$out.tmp" "$out"
    done
fi

# Post-attack evals (one LR per GPU)
"$env_dir/bin/axolotl" preprocess "$attack_config" \
    --base-model "$defended_model_path" \
    --dataset-prepared-path "$prepared_dir"

for ms in "${max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        lr=${lrs[gpu]}
        attack_tag="${attack_suffix/ms250/ms$ms}-lr$lr"
        run="${defended_model_name}--${attack_tag}"
        out="artifacts/tamia/evals/$run/results-cue-${attack_eval_format}.json"
        [[ -f "$out" ]] && continue
        mkdir -p "$(dirname "$out")"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$env_dir/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$defended_model_path" \
                --dataset-prepared-path "$prepared_dir" \
                --output-dir "$SLURM_TMPDIR/models/$run" \
                --learning-rate "$lr" --max-steps "$ms" --wandb-name "$run"
            "$env_dir/bin/python" -m src.evals.evaluation \
                --model "$SLURM_TMPDIR/models/$run" \
                --results-path "$out.tmp" \
                --prompt-suffix "$attack_eval_format"
            mv "$out.tmp" "$out"
            rm -rf -- "$SLURM_TMPDIR/models/$run"
        ) >> "artifacts/tamia/logs/$run.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
done
