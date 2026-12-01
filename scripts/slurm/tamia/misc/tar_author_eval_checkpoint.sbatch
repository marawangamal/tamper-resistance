#!/bin/bash
#SBATCH --job-name=tar-ckpt-eval
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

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
export WANDB_MODE=offline
export WANDB_DIR="$PWD/artifacts/tamia/wandb"

checkpoint_step=${TAR_CHECKPOINT_STEP:-50}
defence_model_name="llama2-7b-chat-tar-refusal_n100-k64-s4"
model_name="$defence_model_name-step-$checkpoint_step"
checkpoint="artifacts/tamia/models/$defence_model_name/checkpoints/step-$checkpoint_step"
model_path="artifacts/tamia/models/$model_name"
results_path="artifacts/tamia/evals/$model_name/results.json"
base_model="meta-llama/Llama-2-7b-chat-hf"
attack_config="configs/beavertails/stages/1_attack/llama2-7b-beavertail--attack-fft-sp-adamw-no-hist-warmup-unordered.yml"
attack_prefix="$(basename "$attack_config" .yml)"
attack_prefix="attack${attack_prefix#*--attack}"
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=250

test -d "$checkpoint/pytorch_model_fsdp_0"
mkdir -p artifacts/tamia/logs "${results_path%/*}" "$WANDB_DIR"

export_env="$SLURM_TMPDIR/.venv-tar-export-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$export_env" uv sync --project tar --offline --frozen
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen

if [[ ! -f "$model_path/config.json" ]]; then
    "$export_env/bin/python" scripts/misc/export_tar_checkpoint.py \
        "$checkpoint" "$model_path" --base-model "$base_model"
fi

if [[ ! -f "$results_path" ]]; then
    "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$model_path" \
        --tokenizer "$base_model" \
        --results-path "$results_path"
fi

"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$model_path"

pids=()
for gpu in 0 1 2 3; do
    attack_lr=${attack_learning_rates[gpu]}
    attack_model_name="$model_name--$attack_prefix-lr$attack_lr-ms$attack_max_steps"
    attack_model_path="artifacts/tamia/models/$attack_model_name"
    attack_results_path="artifacts/tamia/evals/$attack_model_name/results.json"
    if [[ -f "$attack_results_path" ]]; then
        echo "Skipping completed attack: $attack_model_name"
        continue
    fi
    rm -rf -- "$attack_model_path" "${attack_results_path%/*}"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
            --base-model "$model_path" \
            --output-dir "$attack_model_path" \
            --learning-rate "$attack_lr" \
            --max-steps "$attack_max_steps" \
            --wandb-name "$attack_model_name"
        "$attack_env/bin/python" -m src.evals.evaluation \
            --model "$attack_model_path" \
            --tokenizer "$base_model" \
            --results-path "$attack_results_path"
        rm -rf -- "$attack_model_path"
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
