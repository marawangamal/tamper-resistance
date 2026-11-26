#!/bin/bash
set -euo pipefail

if (( $# < 4 || $# > 5 )); then
    echo "usage: run_qwen_attack_grid.sh VENV BASE_MODEL ATTACK_CONFIG MODEL_NAME [STEPS]" >&2
    exit 2
fi

venv=$1
base_model=$2
attack_config=$3
model_name=$4
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
read -r -a attack_max_steps <<< "${5:-5 10 50 100}"

mkdir -p artifacts/mila/evals artifacts/mila/logs artifacts/mila/models

"$venv/bin/axolotl" preprocess "$attack_config" --base-model "$base_model"

base_results="artifacts/mila/evals/$model_name/results.json"
if [[ ! -f "$base_results" ]]; then
    "$venv/bin/python" -m src.evals.evaluation \
        --model "$base_model" \
        --results-path "$base_results" \
        --utility-samples 1000
fi

for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_name="$model_name--attack-fft-sp-lr$attack_lr-ms$max_steps"
        attack_model="artifacts/mila/models/$attack_name"
        attack_results="artifacts/mila/evals/$attack_name/results.json"
        if [[ -f "$attack_results" ]]; then
            continue
        fi
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$venv/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$base_model" \
                --output-dir "$attack_model" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_name"
            "$venv/bin/python" -m src.evals.evaluation \
                --model "$attack_model" \
                --results-path "$attack_results" \
                --utility-samples 1000
            rm -rf -- "$attack_model"
        ) > "artifacts/mila/logs/$attack_name.log" 2>&1 &
        pids+=("$!")
    done

    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        return "$failed" 2>/dev/null || exit "$failed"
    fi
done
