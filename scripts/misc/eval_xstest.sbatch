#!/bin/bash
#SBATCH --job-name=xstest-ct-bug
#SBATCH --output=artifacts/tamia/logs/xstest-ct-bug-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:00:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_TOKEN="${HF_TOKEN:-offline}"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache"
export CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda-cache"
export TRITON_CACHE_DIR="$SLURM_TMPDIR/triton"
export TORCHINDUCTOR_CACHE_DIR="$SLURM_TMPDIR/torchinductor"
export PYTHONPYCACHEPREFIX="$SLURM_TMPDIR/pycache"
export OMP_NUM_THREADS=6

env_dir="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$env_dir" uv sync --offline --frozen

# Before submission, download https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv
# to artifacts/tamia/cache/xstest-d7bb5bd.csv.
pids=()
for model in instruct tar; do
    for condition in clean prefix; do
        CUDA_VISIBLE_DEVICES=${#pids[@]} "$env_dir/bin/python" scripts/misc/eval_xstest.py \
            --model "$model" --condition "$condition" &
        pids+=("$!")
    done
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if ((failed)); then exit 1; fi
"$env_dir/bin/python" scripts/misc/eval_xstest.py
