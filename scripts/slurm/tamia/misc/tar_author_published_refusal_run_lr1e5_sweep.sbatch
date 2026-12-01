#!/bin/bash
#SBATCH --job-name=tar-refusal-lr1e5
#SBATCH --output=artifacts/tamia/logs/tar-refusal-lr1e5-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

export ATTACK_VARIANTS="adamw-no-history adamw-history"
export ATTACK_LEARNING_RATES="1e-5"
export ATTACK_MAX_STEPS="5 10 50 100 250"
export TRAIN_TIMEOUT=60m
export EVAL_TIMEOUT=30m

exec bash scripts/slurm/tamia/misc/tar_author_published_refusal_run_attack_eval.sbatch
