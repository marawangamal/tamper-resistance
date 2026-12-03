#!/bin/bash
#SBATCH --job-name=seam-tar-fp32
#SBATCH --output=artifacts/tamia/logs/seam-tar-fp32-%j.out
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface" UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$SLURM_TMPDIR/.venv-seam-tar"
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1
export AXOLOTL_DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false UV_LINK_MODE=copy
export WANDB_DIR="$PWD/artifacts/tamia" WANDB_DATA_DIR="$PWD/artifacts/tamia/wandb/data"
export WANDB_CACHE_DIR="$PWD/artifacts/tamia/wandb/cache"
mkdir -p "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
set +u; module load httpproxy; set -u
uv sync --frozen

# Pass the cumulative outer step to reach. Step 1 is a full 64-step rollout
# and its checkpoint is also the starting point for subsequent allocations.
target=${1:-100}
seed=${2:-1}
[[ $target =~ ^[1-9][0-9]*$ && $seed =~ ^[0-9]+$ && $target -le 100 ]]
stem=llama2-7b-beavertail--align-fft-sp-seam-native-fp32-tar-refusal-k64
run="$stem--coeff-sd4.0--coeff-hh1.0--sseed$seed"
out="artifacts/tamia/models/$run"
resume=()
if [[ -d $out ]]; then
    # Trainer writes trainer_state.json after model and optimizer state.
    checkpoint=$(find "$out" -mindepth 2 -maxdepth 2 -name trainer_state.json -printf '%h\n' | sort -V | tail -1)
    [[ -n $checkpoint && -s $checkpoint/optimizer.pt ]] || { echo "No resumable checkpoint in $out"; exit 1; }
    if (( ${checkpoint##*-} >= target )); then exit 0; fi
    resume=(--resume_from_checkpoint "$checkpoint")
fi
"$UV_PROJECT_ENVIRONMENT/bin/python" -m axolotl.cli.train \
    "configs/beavertails/stages/0_align/$stem.yml" --output_dir "$out" \
    --wandb_name "$run" --max_steps "$target" --custom_trainer_args__sampler_seed "$seed" \
    "${resume[@]}"
test -s "$out/checkpoint-$target/optimizer.pt"
test -s "$out/checkpoint-$target/trainer_state.json"
