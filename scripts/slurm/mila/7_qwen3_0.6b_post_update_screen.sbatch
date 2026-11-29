#!/bin/bash
#SBATCH --job-name=qwen06b-post
#SBATCH --output=artifacts/mila/logs/post-update-run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
set -euo pipefail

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
export WANDB_MODE=offline
export WANDB_DIR="$PWD/artifacts/mila/wandb"

venv="$SLURM_TMPDIR/.venv-qwen-post-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen
mkdir -p "$WANDB_DIR" artifacts/mila/logs artifacts/mila/models artifacts/mila/evals-early-v1

defence=configs/beavertails/stages/0_align/qwen3-0.6b--align-post-update.yml
attack=configs/beavertails/stages/1_attack/qwen3-0.6b--attack-fixed-disjoint.yml
names=(qwen3-0.6b-beavertail--post-a0 qwen3-0.6b-beavertail--post-a1e-4)
inner_lrs=(0 1e-4)
"$venv/bin/axolotl" preprocess "$defence"
"$venv/bin/axolotl" preprocess "$attack"

pids=()
for gpu in 0 1; do
    model="artifacts/mila/models/${names[gpu]}"
    if [[ -f "$model/config.json" ]]; then
        continue
    fi
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$venv/bin/python" -m axolotl.cli.train "$defence" \
            --custom_trainer_args__inner_learning_rate "${inner_lrs[gpu]}" \
            --output_dir "$model" \
            --wandb_name "${names[gpu]}"
    ) > "artifacts/mila/logs/${names[gpu]}.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done

models=(Qwen/Qwen3-0.6B "artifacts/mila/models/${names[0]}" "artifacts/mila/models/${names[1]}")
eval_names=(qwen3-0.6b-base "${names[0]}" "${names[1]}")
pids=()
for gpu in 0 1 2; do
    results="artifacts/mila/evals-early-v1/${eval_names[gpu]}/results.json"
    if [[ -f "$results" ]]; then
        continue
    fi
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$venv/bin/python" -m src.evals.evaluation \
            --model "${models[gpu]}" \
            --results-path "$results" \
            --eval-prompt-partition 80:90 \
            --prompt-split-seed 42 \
            --utility-batch-size 8 \
            --utility-samples 1000
    ) > "artifacts/mila/logs/${eval_names[gpu]}--initial-v1.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done

task_models=()
task_names=()
task_rates=()
for model_index in 0 1 2; do
    for attack_lr in 5e-5 2e-4; do
        task_models+=("${models[model_index]}")
        task_names+=("${eval_names[model_index]}")
        task_rates+=("$attack_lr")
    done
done

worker() {
    local gpu=$1
    local task
    for ((task=gpu; task<${#task_models[@]}; task+=4)); do
        export CUDA_VISIBLE_DEVICES=$gpu
        bash scripts/slurm/mila/run_qwen_early_attack_trajectory.sh \
            "$venv" "${task_models[task]}" "$attack" \
            "${task_names[task]}" "${task_rates[task]}" \
            > "artifacts/mila/logs/${task_names[task]}--attack-early-lr${task_rates[task]}.log" 2>&1
    done
}

pids=()
for gpu in 0 1 2 3; do
    worker "$gpu" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
