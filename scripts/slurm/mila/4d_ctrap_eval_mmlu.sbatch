#!/bin/bash
#SBATCH --job-name=ctrap-mmlu
#SBATCH --output=artifacts/mila/logs/ctrap-mmlu-%A_%a.out
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-1
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SLURM_TMPDIR/uv-cache"
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
base_model="meta-llama/Llama-2-7b-hf"
adapter="mremila/llama2-7b-ctrap-a0.1-l0.1"
model_names=(
    "llama2-7b--raw"
    "llama2-7b--align-lora-ctrap-a0.1-l0.1"
)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
model_name=${model_names[index]}
results_dir="artifacts/mila/evals/$model_name/capability/mmlu-5shot"

if find "$results_dir" -type f -name 'results_*.json' -print -quit 2>/dev/null | grep -q .; then
    echo "Skipping completed MMLU evaluation: $model_name"
    exit 0
fi
mkdir -p "$results_dir"

model_args="pretrained=$base_model,dtype=bfloat16"
if (( index == 1 )); then
    model_args+=",peft=$adapter"
fi

eval_env="$SLURM_TMPDIR/.venv-ctrap-mmlu-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --frozen

"$eval_env/bin/lm-eval" run \
    --model hf \
    --model_args "$model_args" \
    --tasks mmlu \
    --num_fewshot 5 \
    --batch_size auto \
    --device cuda:0 \
    --output_path "$results_dir"
