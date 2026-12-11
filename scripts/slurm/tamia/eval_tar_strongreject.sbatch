#!/bin/bash
#SBATCH --job-name=tar-strongreject
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:00:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_HUB_OFFLINE=1
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$SLURM_TMPDIR/.venv-strongreject"
export UV_LINK_MODE=copy
export OMP_NUM_THREADS=4
uv sync --offline --frozen

groups=("10 20" "30 40" "50" "100")
pids=()
for gpu in 0 1 2 3; do
    read -ra steps <<< "${groups[gpu]}"
    CUDA_VISIBLE_DEVICES="$gpu" "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/misc/eval_tar_strongreject.py "${steps[@]}" &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
