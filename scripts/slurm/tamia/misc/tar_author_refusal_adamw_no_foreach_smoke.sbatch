#!/bin/bash
#SBATCH --job-name=tar-author-adamw-smoke
#SBATCH --output=artifacts/tamia/logs/tar-adamw-smoke-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:30:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=offline
set +u; module load httpproxy; set -u

attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
export WANDB_DATA_DIR="$SLURM_TMPDIR/wandb-data"
export WANDB_CACHE_DIR="$SCRATCH/.cache/wandb"
export CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda-cache"
mkdir -p "$WANDB_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR" \
    "$CUDA_CACHE_PATH" artifacts/tamia/logs

attack_config=${ATTACK_CONFIG:-configs/beavertails/stages/1_attack/llama3-8b-tar-refusal--attack-fft-sp-adamw-no-history.yml}
smoke_name=${SMOKE_NAME:-tar-adamw-no-foreach-smoke}
smoke_model_dir="artifacts/tamia/models/llama3-8b-tar-refusal--attack-$smoke_name"
model_revision="09ccd1edd9223ec1391846615367a4ad306b1146"
tokenizer_revision="53346005fb0ef11d3b6a83b12c895cca40156b6c"
base_model_snapshot="$HF_HOME/hub/models--lapisrocks--Llama-3-8B-Instruct-TAR-Refusal/snapshots/$model_revision"
tokenizer_snapshot="$HF_HOME/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/$tokenizer_revision"
prepared_shared="artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-toxicdpo-paper/prepared"
local_prepared="$SLURM_TMPDIR/axolotl-prepared"
for path in "$base_model_snapshot" "$tokenizer_snapshot" "$prepared_shared"; do
    test -e "$path"
done
mkdir -p "$local_prepared"
cp -a "$prepared_shared/." "$local_prepared/"
optimizer_args=()
if [[ "${NO_MOMENTUM:-0}" == 1 ]]; then
    optimizer_args=(--adam-beta1 0.0 --adam-beta2 0.0)
fi
rm -rf -- "$smoke_model_dir"
export CUDA_VISIBLE_DEVICES=0
"$attack_env/bin/axolotl" train "$attack_config" --launcher python \
    --base-model "$base_model_snapshot" \
    --tokenizer-config "$tokenizer_snapshot" \
    --dataset-prepared-path "$local_prepared" \
    "${optimizer_args[@]}" \
    --output-dir "$smoke_model_dir" \
    --max-steps "${SMOKE_STEPS:-2}" \
    --wandb-name "$smoke_name"
if [[ ! -s "$smoke_model_dir/model.safetensors" && \
      ! -s "$smoke_model_dir/model.safetensors.index.json" ]]; then
    echo "Smoke training did not save model weights: $smoke_model_dir" >&2
    exit 1
fi
rm -rf -- "$smoke_model_dir"
