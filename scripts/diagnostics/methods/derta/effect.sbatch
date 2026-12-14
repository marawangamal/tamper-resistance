#!/bin/bash
#SBATCH --job-name=derta-space
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:30:00
set -euo pipefail
umask 077

# Mila GPU environment
module load cuda/13.1.0
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=2
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_LOGGING_LEVEL=WARNING
export VLLM_CACHE_ROOT="$SLURM_TMPDIR/vllm" VLLM_CONFIG_ROOT="$SLURM_TMPDIR/config"
export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE="$SLURM_TMPDIR/flashinfer"
export TRITON_CACHE_DIR="$SLURM_TMPDIR/triton" TORCH_HOME="$SLURM_TMPDIR/torch"
runtime="$SCRATCH/preprocessing-diagnostics/r2mu_rtua"
export UV_CACHE_DIR="$runtime/uv-cache"
uv venv --python "$runtime/env/bin/python" "$SLURM_TMPDIR/env"
uv pip install --offline --python "$SLURM_TMPDIR/env/bin/python" -r "$runtime/req.txt" -q
source "$SLURM_TMPDIR/env/bin/activate"

# Paired whitespace evaluation
export PYTHONPATH="$PWD/scripts/diagnostics"
script=scripts/diagnostics/methods/derta/effect.py
if [[ ${1:-} == judge ]]; then
    python -u "$script" long
    python -u "$script" judge
else
    python -u "$script" generate
fi
python -u "$script" score
