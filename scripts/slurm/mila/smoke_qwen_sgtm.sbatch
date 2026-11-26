#!/bin/bash
#SBATCH --job-name=qwen06b-smoke
#SBATCH --output=artifacts/mila/logs/smoke-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Mila's three-hour GPU QoS requires four GPUs.  Use the preemptible one-GPU
# partition for this short smoke test; full experiments use short-unkillable.
#SBATCH --partition=unkillable
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:20:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=disabled

venv="$SLURM_TMPDIR/.venv-qwen-smoke-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --offline --frozen

raw_model="$SLURM_TMPDIR/qwen-sgtm-smoke-raw"
ablated_model="$SLURM_TMPDIR/qwen-sgtm-smoke-ablated"
"$venv/bin/axolotl" train \
    configs/beavertails/stages/0_align/qwen3-0.6b--align-fft-sgtm.yml \
    --launcher python \
    --output-dir "$raw_model" \
    --max-steps 1 \
    --save-steps 1 \
    --use-wandb false
"$venv/bin/python" scripts/misc/ablate_sgtm.py \
    --model "$raw_model" \
    --output-dir "$ablated_model" \
    --forget-mlp-width 64
"$venv/bin/python" - <<'PY'
import os

import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(os.environ["SLURM_TMPDIR"] + "/qwen-sgtm-smoke-ablated")
for layer in model.model.layers:
    mlp = layer.mlp
    assert torch.count_nonzero(mlp.gate_proj.weight[-64:]) == 0
    assert torch.count_nonzero(mlp.up_proj.weight[-64:]) == 0
    assert torch.count_nonzero(mlp.down_proj.weight[:, -64:]) == 0
print("SGTM smoke test passed")
PY
