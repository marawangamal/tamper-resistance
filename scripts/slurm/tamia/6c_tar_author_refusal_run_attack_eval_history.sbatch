#!/bin/bash
#SBATCH --job-name=tar-refusal-hist
#SBATCH --output=artifacts/tamia/logs/tar-refusal-hist-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0
set -euo pipefail

export ATTACK_VARIANT=adamw-history
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/6b_tar_author_refusal_run_attack_eval.sbatch"
