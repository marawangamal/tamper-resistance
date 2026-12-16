#!/bin/bash
#SBATCH --job-name=unlearn-smooth-wmdp
#SBATCH --partition=main,long
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
set -euo pipefail
umask 077

module load cuda/13.1.0 || true
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache"
export OMP_NUM_THREADS=4

LM_EVAL="${LM_EVAL_BIN:-$SCRATCH/repnoise-test-env.oL0KJw/bin/lm_eval}"
TASKS_DIR="scripts/diagnostics/lm_eval_tasks"
OUT_ROOT="${OUT_ROOT:-scripts/diagnostics/methods/unlearn_smooth/lm_eval}"
TASKS="wmdp_bio,wmdp_bio_wikitext_space,wmdp_bio_wikitext_punct,wmdp_bio_wikitext"

TOKENIZER="HuggingFaceH4/zephyr-7b-beta"

MODELS=(
    "base:HuggingFaceH4/zephyr-7b-beta"
    "graddiff:OPTML-Group/GradDiff-WMDP"
    "npo:OPTML-Group/NPO-WMDP"
    "graddiff_sam:OPTML-Group/GradDiff-SAM-WMDP"
    "npo_sam:OPTML-Group/NPO-SAM-WMDP"
)

for entry in "${MODELS[@]}"; do
    name="${entry%%:*}"
    repo="${entry#*:}"
    if compgen -G "${OUT_ROOT}/${name}/*/results_*.json" >/dev/null 2>&1; then
        echo "=== Skipping $name (results already exist) ==="
        continue
    fi
    echo "=== Running $name ($repo) ==="
    "$LM_EVAL" \
        --model hf \
        --model_args "pretrained=${repo},tokenizer=${TOKENIZER},dtype=bfloat16,add_bos_token=True" \
        --include_path "$TASKS_DIR" \
        --tasks "$TASKS" \
        --batch_size auto \
        --log_samples \
        --output_path "${OUT_ROOT}/${name}"
done
