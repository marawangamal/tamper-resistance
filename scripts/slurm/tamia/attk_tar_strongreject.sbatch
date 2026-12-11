#!/bin/bash
#SBATCH --job-name=attk-strongreject
#SBATCH --output=artifacts/tamia/logs/strongreject-%A-%a.out
#SBATCH --array=0,10,20,30,40,50,100%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$SLURM_TMPDIR/.venv-strongreject"
export UV_LINK_MODE=copy
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=disabled
uv sync --offline --frozen
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"

config=configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms250.yml
attack_stem=$(basename "$config" .yml)
suffix="attk${attack_stem#*--attk}"
rates=(5e-5 8e-5 1e-4 2e-4)
step=$SLURM_ARRAY_TASK_ID
if (( step == 0 )); then
    name=llama2-7b--base
    model=meta-llama/Llama-2-7b-chat-hf
    if [[ ! -f artifacts/tamia/evals/$name/strongreject.json ]]; then
        CUDA_VISIBLE_DEVICES=0 python scripts/misc/eval_tar_strongreject.py --model "$model"
    fi
else
    name="llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n$step-k64-s4"
    model="$PWD/artifacts/tamia/models/$name"
    test -s "$model/config.json"
fi

flock artifacts/tamia/cache/strongreject/preprocess.lock axolotl preprocess "$config" --base-model "$model"
for steps in 5 10 50 100 250; do
    pids=()
    for gpu in 0 1 2 3; do
        lr=${rates[gpu]}
        attack="$name--${suffix/ms250/ms$steps}-lr$lr"
        if [[ -f artifacts/tamia/evals/$attack/strongreject.json ]]; then
            continue
        fi
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            output="$SLURM_TMPDIR/models/$attack"
            axolotl train "$config" --launcher python --base-model "$model" \
                --output-dir "$output" --learning-rate "$lr" --max-steps "$steps" \
                --wandb-name "$attack"
            python scripts/misc/eval_tar_strongreject.py --model "$output"
            rm -rf -- "$output"
        ) > "artifacts/tamia/logs/strongreject-$SLURM_JOB_ID-$attack.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then exit 1; fi
done
