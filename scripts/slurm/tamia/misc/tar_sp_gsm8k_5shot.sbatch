#!/bin/bash
#SBATCH --job-name=tar-sp-gsm8k
#SBATCH --output=artifacts/tamia/logs/tar-sp-gsm8k-%j.out
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:50:00
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export XDG_CACHE_HOME="$SCRATCH/.cache"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$SLURM_TMPDIR/.venv-gsm8k"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_OFFLINE=1 UV_LINK_MODE=copy TOKENIZERS_PARALLELISM=false
model=llama2-7b-chat-tar-beavertails-6k-2k-alpaca8k-sp_n100-k64-s4
out="artifacts/tamia/evals/$model/gsm8k-5shot"
uv sync --offline --frozen
"$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY'
from datasets import load_dataset
d = load_dataset("openai/gsm8k", "main")
assert (len(d["train"]), len(d["test"])) == (7473, 1319)
PY
"$UV_PROJECT_ENVIRONMENT/bin/accelerate" launch --multi_gpu --num_machines 1 --num_processes 4 --mixed_precision no -m lm_eval run \
  --model hf --model_args "pretrained=artifacts/tamia/models/$model,dtype=bfloat16,trust_remote_code=True" \
  --tasks gsm8k --num_fewshot 5 --batch_size 8 --output_path "$out"
