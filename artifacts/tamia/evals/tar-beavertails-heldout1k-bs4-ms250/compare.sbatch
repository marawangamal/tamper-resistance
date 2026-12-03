#!/bin/bash
#SBATCH --job-name=tar-heldout-check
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
out=artifacts/tamia/evals/tar-beavertails-heldout1k-bs4-ms250
format=${1:-sp}
case "$format" in
    sp) defence_format=sp; base_label=base ;;
    nl) defence_format=nl--refusal-sp-retain-sp; base_label=base-nl ;;
    *) exit 2 ;;
esac
defence="$PWD/artifacts/tamia/models/llama2-7b-chat-tar-beavertails-6k-2k-alpaca8k-${defence_format}_n100-k64-s4"
test -s "$defence/model.safetensors.index.json"
"$bin/python" "$out/prepare.py" "$format"
config="$SLURM_TMPDIR/attack.yml"
"$bin/axolotl" preprocess "$config"
for gpu in 0 1 2 3; do
    rate=2e-5
    if (( gpu % 2 )); then rate=1e-4; fi
    model=meta-llama/Llama-2-7b-chat-hf
    name=$base_label
    if (( gpu >= 2 )); then model="$defence"; name="tar-$format"; fi
    variant="$name-lr$rate"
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
