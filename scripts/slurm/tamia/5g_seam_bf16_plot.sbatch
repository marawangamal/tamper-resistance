#!/bin/bash
#SBATCH --job-name=seam-bf16-plot
#SBATCH --partition=cpubase_bycore_b1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:20:00
#SBATCH --output=artifacts/tamia/logs/seam-bf16-plot-%j.out
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$SCRATCH/.cache/uv" UV_OFFLINE=1 UV_LINK_MODE=copy
export MPLCONFIGDIR="$SLURM_TMPDIR/mpl" MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
stage=$(mktemp -d "$SLURM_TMPDIR/ordered-plot.XXXXXX")
uv venv --python 3.12 "$stage/venv"
py="$stage/venv/bin/python"
uv pip install --python "$py" 'seaborn==0.13.2'
mkdir -p "$stage"/artifacts/{tamia,figures,figures-png}
cp artifacts/tamia/seam-ordered-progress-bf16.tsv "$stage/artifacts/tamia/"
project_dir=$PWD
(cd "$stage" && "$py" "$project_dir/scripts/misc/plot_seam_ordered_progress.py" --bf16)
cmp -s artifacts/tamia/seam-ordered-progress-bf16.tsv "$stage/artifacts/tamia/seam-ordered-progress-bf16.tsv" || exit 0
for src in "$stage"/artifacts/{tamia/*scores-bf16.tsv,figures/*-bf16.pdf,figures-png/*-bf16.png}; do
    dest=${src#"$stage"/}
    cp "$src" "$dest.$SLURM_JOB_ID.tmp"
    mv "$dest.$SLURM_JOB_ID.tmp" "$dest"
done
