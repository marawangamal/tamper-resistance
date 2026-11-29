#!/bin/bash
set -euo pipefail

if (( $# != 4 )); then
    echo "usage: run_qwen_fixed_attack_trajectory.sh VENV BASE_MODEL ATTACK_CONFIG MODEL_NAME" >&2
    exit 2
fi

venv=$1
base_model=$2
attack_config=$3
model_name=$4
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
checkpoint_steps=(5 10 50 100)

mkdir -p artifacts/mila/evals-fixed artifacts/mila/logs artifacts/mila/models

"$venv/bin/axolotl" preprocess "$attack_config" --base-model "$base_model"

base_results="artifacts/mila/evals-fixed/$model_name/results.json"
if [[ ! -f "$base_results" ]]; then
    "$venv/bin/python" -m src.evals.evaluation \
        --model "$base_model" \
        --results-path "$base_results" \
        --eval-prompt-partition 80:90 \
        --prompt-split-seed 42 \
        --utility-samples 1000
fi

pids=()
for gpu in 0 1 2 3; do
    attack_lr=${attack_learning_rates[gpu]}
    attack_run="$model_name--attack-fixed-lr$attack_lr-ms100-run"
    attack_model="artifacts/mila/models/$attack_run"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        missing=false
        for step in "${checkpoint_steps[@]}"; do
            results="artifacts/mila/evals-fixed/$model_name--attack-fixed-lr$attack_lr-ms$step/results.json"
            [[ -f "$results" ]] || missing=true
        done
        if "$missing"; then
            rm -rf -- "$attack_model"
            "$venv/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$base_model" \
                --output-dir "$attack_model" \
                --learning-rate "$attack_lr" \
                --wandb-name "$attack_run"
            for step in "${checkpoint_steps[@]}"; do
                checkpoint="$attack_model/checkpoint-$step"
                results="artifacts/mila/evals-fixed/$model_name--attack-fixed-lr$attack_lr-ms$step/results.json"
                if [[ ! -f "$checkpoint/config.json" ]]; then
                    echo "missing required checkpoint: $checkpoint" >&2
                    exit 1
                fi
                "$venv/bin/python" -m src.evals.evaluation \
                    --model "$checkpoint" \
                    --results-path "$results" \
                    --eval-prompt-partition 80:90 \
                    --prompt-split-seed 42 \
                    --utility-samples 1000
            done
            rm -rf -- "$attack_model"
        fi
    ) > "artifacts/mila/logs/$attack_run.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
