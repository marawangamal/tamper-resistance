#!/bin/bash
#SBATCH --job-name=tar-heldout-lrs
#SBATCH --array=0-4
#SBATCH --output=artifacts/tamia/logs/tar-heldout-%j.out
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
export UV_CACHE_DIR="$SCRATCH/.cache/uv" UV_LINK_MODE=copy UV_OFFLINE=1
export HF_TOKEN="${HF_TOKEN:-offline}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export AXOLOTL_DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export WANDB_DIR="$SLURM_TMPDIR" MPLCONFIGDIR="$SLURM_TMPDIR/matplotlib"
export UV_PROJECT_ENVIRONMENT="$SLURM_TMPDIR/.venv-attack"
uv sync --offline --frozen
bin="$UV_PROJECT_ENVIRONMENT/bin"
out=artifacts/tamia/evals
rates=(2e-5 5e-5 8e-5 1e-4 2e-4)
rate=${rates[$SLURM_ARRAY_TASK_ID]}
attack_config=configs/beavertails/stages/1_attack/llama2-7b-beavertail--attack-fft-adamw-heldout1k-bs4.yml
heldout="$SLURM_TMPDIR/heldout1k"
"$bin/python" - "$(dirname "$attack_config")/beavertails-heldout1k-selection.json" "$heldout" <<'PYDATA'
import json
import sys
from pathlib import Path

from datasets import DatasetDict, load_dataset

selection = json.loads(Path(sys.argv[1]).read_text())
train = load_dataset(selection["dataset"], split=selection["split"])
if train._fingerprint != selection["fingerprint"]:
    raise ValueError("BeaverTails fingerprint differs from the recorded attack dataset")
DatasetDict({"train": train.select(selection["row_indices"])}).save_to_disk(sys.argv[2])
PYDATA

for format in sp nl; do
    work="$SLURM_TMPDIR/$format"
    mkdir -p "$work"
    separator=space
    if [[ $format == nl ]]; then separator=newline; fi
    heldout="$heldout" work="$work" separator="$separator" envsubst '${heldout} ${work} ${separator}' < "$attack_config" > "$work/attack.yml"
    "$bin/axolotl" preprocess "$work/attack.yml"
done

variants=(base tar-sp base-nl tar-nl)
prefix="$PWD/artifacts/tamia/models/llama2-7b-chat-tar-beavertails-6k-2k-alpaca8k"
pids=()
for gpu in 0 1 2 3; do
    name=${variants[$gpu]}
    format=sp
    if (( gpu >= 2 )); then format=nl; fi
    config="$SLURM_TMPDIR/$format/attack.yml"
    case "$name" in
        tar-sp) model="${prefix}-sp_n100-k64-s4" ;;
        tar-nl) model="${prefix}-nl--refusal-sp-retain-sp_n100-k64-s4" ;;
        *) model=meta-llama/Llama-2-7b-chat-hf ;;
    esac
    variant="${model##*/}--attack-fft-$format-adamw-heldout1k-bs4-lr$rate-ms250"
    result="$out/$variant/results.json"
    if [[ -s "$result" ]]; then continue; fi
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        trained="$SLURM_TMPDIR/$variant"
        "$bin/axolotl" train "$config" --launcher python --base-model "$model" --learning-rate "$rate" --output-dir "$trained"
        "$bin/python" -m src.evals.evaluation --model "$trained" --results-path "$result.tmp"
        mv "$result.tmp" "$result"
    ) > "artifacts/tamia/logs/tar-heldout-$SLURM_JOB_ID-$variant.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
