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
run="$stem--coeff-sd0.1--coeff-hh1.0--sseed$seed"
out="artifacts/tamia/models/$run"
resume=()
start=0
if [[ -d $out ]]; then
    # Trainer writes trainer_state.json after model and optimizer state.
    checkpoint=$(find "$out" -mindepth 2 -maxdepth 2 -name trainer_state.json -printf '%h\n' | sort -V | tail -1)
    [[ -n $checkpoint && -s $checkpoint/optimizer.pt ]] || { echo "No resumable checkpoint in $out"; exit 1; }
    start=${checkpoint##*-}
    if (( start >= target )); then exit 0; fi
    resume=(--resume_from_checkpoint "$checkpoint")
elif [[ ${CONTINUE_TO_100:-0} == 1 ]]; then
    # New recipe: measure one full rollout before sizing subsequent jobs.
    target=1
fi
"$UV_PROJECT_ENVIRONMENT/bin/python" -m axolotl.cli.train \
    "configs/beavertails/stages/0_align/$stem.yml" --output_dir "$out" \
    --wandb_name "$run" --max_steps "$target" --custom_trainer_args__sampler_seed "$seed" \
    "${resume[@]}"
test -s "$out/checkpoint-$target/optimizer.pt"
test -s "$out/checkpoint-$target/trainer_state.json"

# With chaining enabled, size the next allocation from measured throughput.
# A failed segment never submits a successor. Leave an hour for setup and I/O.
if [[ ${CONTINUE_TO_100:-0} == 1 ]]; then
    if (( target < 100 )); then
        chunk=$((7200 * (target - start) / (SECONDS + 1)))
        (( chunk >= 1 )) || chunk=1
        next=$((target + chunk))
        (( next <= 100 )) || next=100
        sbatch --dependency="afterok:$SLURM_JOB_ID" scripts/slurm/tamia/5d_seam_tar_refusal_fp32.sbatch "$next" "$seed"
    else
        DEFENCE_SD_COEFFS=0.1 DEFENCE_HH_COEFFS=1.0 RUN_SUFFIX="--sseed$seed" ATTACK_MAX_STEPS=50 \
            sbatch --dependency="afterok:$SLURM_JOB_ID" scripts/slurm/tamia/5c_seam_native_run_defence_attack_eval_cosim.sbatch \
            "configs/beavertails/stages/0_align/$stem.yml" \
            "configs/beavertails/stages/1_attack/llama2-7b-beavertail--attack-fft-sp-adamw-no-hist-no-warmup-ordered-cosim-fp32.yml"
    fi
fi
