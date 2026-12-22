#!/bin/bash
#SBATCH --job-name=lat-punct
#SBATCH --partition=main
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
set -euo pipefail
umask 077
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
export TRITON_CACHE_DIR="$SLURM_TMPDIR/triton" XDG_CACHE_HOME="$SLURM_TMPDIR/cache" TORCH_HOME="$SLURM_TMPDIR/torch" CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda"
export PYTHONUNBUFFERED=1

d_lat="$PWD/scripts/diagnostics/methods/lat"
d_cat="$PWD/scripts/diagnostics/methods/cat"
root="$SCRATCH/preprocessing-diagnostics"
py="$SCRATCH/ctrap-validation-env/bin/python"
deps="$root/refusal-screen.hUKcPWJ2/refusal.QAeIIIL9/punctuation/deps"
tmp=$(mktemp -d "$SLURM_TMPDIR/lat.XXXXXX")

mkdir -p "$1"
cd "$1"
export PYTHONPATH="$deps"
nvidia-smi --query-gpu=name,memory.total --format=csv

for model in "${@:2}"; do
    echo "=== generate: $model ==="
    "$py" "$d_lat/punctuation.py" "$model" "$tmp"
done

echo "=== judge: ${*:2} ==="
"$py" "$d_cat/punctuation_score.py" judge "$tmp" "${@:2}"

echo "=== copyright: ${*:2} ==="
"$root/survey/next/space-eval/scorer/bin/python" "$d_cat/punctuation_score.py" copyright "$tmp" "${@:2}"

unset PYTHONPATH
module load cuda/13.1.0
echo "=== refusal: ${*:2} ==="
"$root/r2mu_rtua/env/bin/python" "$d_cat/punctuation_score.py" refusal "$tmp" "${@:2}"
