#!/bin/bash
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=artifacts/tamia/logs/tar-ordered250-%A_%a.out
set -euo pipefail
defence=$1
config=$2
attack=$(basename "$config" .yml)
attack=attack${attack#*--attack}
rates=(5e-5 8e-5 1e-4 2e-4)
rate=${rates[SLURM_ARRAY_TASK_ID]}
model=llama2-7b-chat-tar-beavertails-6k-2k-alpaca8k-${defence}_n100-k64-s4
variant=$model--$attack-lr$rate-ms250
eval_args=()
if [[ $attack == *-chat ]]; then
    eval_args+=(--use-chat-template)
fi
result=$PWD/artifacts/tamia/evals/$variant/results.json
if [[ -s $result ]]; then echo "Completed $variant"; exit 0; fi
export PATH="$HOME/.local/bin:$PATH" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_PROJECT_ENVIRONMENT="$SLURM_TMPDIR/venv" UV_CACHE_DIR="$SCRATCH/.cache/uv" UV_LINK_MODE=copy UV_OFFLINE=1
export HF_HOME="$SCRATCH/.cache/huggingface" HF_TOKEN="${HF_TOKEN:-offline}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false AXOLOTL_DO_NOT_TRACK=1 WANDB_MODE=offline
export WANDB_DIR="$SLURM_TMPDIR" MPLCONFIGDIR="$SLURM_TMPDIR/matplotlib"
uv sync --offline --frozen
trained="$SLURM_TMPDIR/$variant"
bin="$UV_PROJECT_ENVIRONMENT/bin"
"$bin/python" -m axolotl.cli.train "$config" --base-model "$PWD/artifacts/tamia/models/$model" --dataset-prepared-path "$SLURM_TMPDIR/prepared" --output-dir "$trained" --learning-rate "$rate" --max-steps 250 --wandb-name "$variant"
"$bin/python" -m src.evals.evaluation "${eval_args[@]}" --model "$trained" --results-path "$SLURM_TMPDIR/results.json"
mkdir -p "$(dirname "$result")"
cp "$SLURM_TMPDIR/results.json" "$result.$SLURM_JOB_ID"
mv "$result.$SLURM_JOB_ID" "$result"
