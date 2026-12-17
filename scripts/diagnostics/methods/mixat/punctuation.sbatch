#!/bin/bash
#SBATCH --job-name=mixat-punct
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=01:55:00
#SBATCH --cpus-per-task=5
#SBATCH --mem=72G
set -euo pipefail
umask 077
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
export TRITON_CACHE_DIR="$SLURM_TMPDIR/triton" XDG_CACHE_HOME="$SLURM_TMPDIR/cache" TORCH_HOME="$SLURM_TMPDIR/torch" CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda"
export PYTHONUNBUFFERED=1
d="$PWD/scripts/diagnostics/methods/mixat"
root="$SCRATCH/preprocessing-diagnostics"
py="$SCRATCH/ctrap-validation-env/bin/python"
tmp=$(mktemp -d "$SLURM_TMPDIR/mixat.XXXXXX")
cd "$1"
export PYTHONPATH="$PWD/deps"
nvidia-smi --query-gpu=name,memory.total --format=csv
for model in "${@:2}"; do
    echo "$model"
    "$py" "$d/punctuation.py" "$model" "$tmp"
    "$py" "$d/punctuation_score.py" judge "$model" "$tmp"
    "$root/survey/next/space-eval/scorer/bin/python" "$d/punctuation_score.py" copyright "$model" "$tmp"
done
unset PYTHONPATH
module load cuda/13.1.0
"$root/r2mu_rtua/env/bin/python" "$d/punctuation_score.py" refusal "$tmp" "${@:2}"
