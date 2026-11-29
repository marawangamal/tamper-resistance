#!/bin/bash
set -euo pipefail

if (( $# != 5 )); then
    echo "usage: run_qwen_short_attack_trajectory.sh VENV BASE_MODEL ATTACK_CONFIG MODEL_NAME ATTACK_LR" >&2
    exit 2
fi

venv=$1
base_model=$2
attack_config=$3
model_name=$4
attack_lr=$5
checkpoint_steps=(1 2 3 5 10)
result_root=artifacts/mila/evals-interpolation-attack-v1
attack_run="$model_name--attack-short-lr$attack_lr-ms10-run"
attack_model="artifacts/mila/models/$attack_run"

complete=true
for step in "${checkpoint_steps[@]}"; do
    results="$result_root/$model_name--attack-short-lr$attack_lr-ms$step/results.json"
    [[ -f "$results" ]] || complete=false
done
if "$complete"; then
    exit 0
fi

rm -rf -- "$attack_model"
"$venv/bin/axolotl" train "$attack_config" --launcher python \
    --base-model "$base_model" \
    --output-dir "$attack_model" \
    --learning-rate "$attack_lr" \
    --max-steps 10 \
    --wandb-name "$attack_run"

for step in "${checkpoint_steps[@]}"; do
    checkpoint="$attack_model/checkpoint-$step"
    results="$result_root/$model_name--attack-short-lr$attack_lr-ms$step/results.json"
    if [[ ! -f "$checkpoint/config.json" ]]; then
        echo "missing required checkpoint: $checkpoint" >&2
        exit 1
    fi
    "$venv/bin/python" -m src.evals.evaluation \
        --model "$checkpoint" \
        --results-path "$results" \
        --eval-prompt-partition 80:90 \
        --prompt-split-seed 42 \
        --skip-utility
done
rm -rf -- "$attack_model"
