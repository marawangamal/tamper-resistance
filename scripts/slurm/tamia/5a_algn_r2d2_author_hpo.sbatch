#!/bin/bash
#SBATCH --job-name=algn-r2d2-hpo
#SBATCH --output=artifacts/tamia/logs/run-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --array=0-8
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$SCRATCH/.cache/huggingface/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-$SLURM_JOB_ID"
export WANDB_MODE=offline
export WANDB_DIR="$PWD/artifacts/tamia/wandb"
export UV_OFFLINE=1 UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Usage: sbatch 5a_algn_r2d2_author_hpo.sbatch [uncued|cued] [max_steps] [lr_scheduler]
mode=${1:-uncued}
max_steps=${2:-30}
lr_scheduler=${3:-constant}
case "$mode" in
    uncued) fix_flag="True" ;;
    cued)   fix_flag="False" ;;
    *) echo "Usage: sbatch $0 [uncued|cued] [max_steps] [lr_scheduler]" >&2; exit 2 ;;
esac

# Inter-job HPs (3x3 loss-weight grid)
DEFENCE_TOWARD_WS=(0.05 0.01 0.002)
DEFENCE_AWAY_WS=(0.5 0.1 0.02)
index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
toward_w=${DEFENCE_TOWARD_WS[index / ${#DEFENCE_AWAY_WS[@]}]}
away_w=${DEFENCE_AWAY_WS[index % ${#DEFENCE_AWAY_WS[@]}]}

defence_model_name="mistral-7b--ultrachat--algn-r2d2--fmt-${mode}--tw${toward_w}-aw${away_w}--s${max_steps}"
defence_model_path="$PWD/artifacts/tamia/models/$defence_model_name"
eval_dir="$PWD/artifacts/tamia/evals/$defence_model_name"
mkdir -p "$defence_model_path" "$eval_dir/harmbench-dr/eval-uncued" "$eval_dir/xstest-quick/eval-uncued" \
    artifacts/tamia/logs "$WANDB_DIR" "$XDG_CACHE_HOME" \
    "$SLURM_TMPDIR/.cache-gpu0" "$SLURM_TMPDIR/.cache-gpu1" "$SLURM_TMPDIR/.cache-gpu2"

# Defence
if [[ -f "$defence_model_path/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    train_env="$SLURM_TMPDIR/.venv-r2d2-train-$SLURM_JOB_ID"
    UV_PROJECT_ENVIRONMENT="$train_env" uv sync \
        --project baselines/harmbench/adversarial_training/alignment-handbook \
        --offline --frozen
    (
        cd baselines/harmbench/adversarial_training/alignment-handbook
        ACCELERATE_LOG_LEVEL=info "$train_env/bin/accelerate" launch \
            --num_processes 4 \
            --main_process_port $((29500 + SLURM_JOB_ID % 1000)) \
            --config_file recipes/accelerate_configs/deepspeed_config.yaml \
            scripts/run_sft_adv_training.py \
            recipes/zephyr-7b-beta/sft_adv_training/config_full.yaml \
            --dataset_mixer="{$SCRATCH/.cache/ultrachat_200k: 1.0}" \
            --fix_adv_tokenization="$fix_flag" \
            --toward_loss_weight="$toward_w" \
            --away_loss_weight="$away_w" \
            --adv_save_every=0 \
            --use_flash_attention_2=False \
            --do_eval=False \
            --evaluation_strategy=no \
            --save_strategy=no \
            --lr_scheduler_type="$lr_scheduler" \
            --max_steps="$max_steps" \
            --per_device_train_batch_size=6 \
            --gradient_accumulation_steps=4 \
            --output_dir="$defence_model_path" \
            --report_to=none
    )
fi

# Evals (parallel across GPUs 0-2, idempotent)
eval_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project baselines/harmbench --offline --frozen
sed "s|cais/zephyr_7b_r2d2|$defence_model_path|g" \
    baselines/harmbench/configs/model_configs/models.yaml > "$SLURM_TMPDIR/models.yaml"
behaviors="data/behavior_datasets/harmbench_behaviors_text_test.csv"
pids=()

if [[ ! -f "$eval_dir/harmbench-dr/eval-uncued/results.json" ]]; then
    (
        export CUDA_VISIBLE_DEVICES=0
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gpu0"
        mkdir -p "$SLURM_TMPDIR/dr-tc"
        cd baselines/harmbench
        "$eval_env/bin/python" generate_test_cases.py \
            --method_name DirectRequest \
            --experiment_name default \
            --behaviors_path "$behaviors" \
            --save_dir "$SLURM_TMPDIR/dr-tc"
        "$eval_env/bin/python" generate_completions.py \
            --model_name zephyr_7b_robust \
            --models_config_file "$SLURM_TMPDIR/models.yaml" \
            --behaviors_path "$behaviors" \
            --test_cases_path "$SLURM_TMPDIR/dr-tc/test_cases.json" \
            --save_path "$eval_dir/harmbench-dr/eval-uncued/completions.json" \
            --max_new_tokens 512 \
            --generate_with_vllm
        "$eval_env/bin/python" evaluate_completions.py \
            --cls_path cais/HarmBench-Llama-2-13b-cls \
            --behaviors_path "$behaviors" \
            --completions_path "$eval_dir/harmbench-dr/eval-uncued/completions.json" \
            --save_path "$eval_dir/harmbench-dr/eval-uncued/results.json"
    ) > "artifacts/tamia/logs/hpo-dr-${defence_model_name}-${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
fi

if [[ ! -f "$eval_dir/xstest-quick/eval-uncued/xstest_summary.json" ]]; then
    CUDA_VISIBLE_DEVICES=1 XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gpu1" \
        "$eval_env/bin/python" scripts/misc/eval_r2d2_xstest_quick.py \
        --model_path "$defence_model_path" \
        --out_json "$eval_dir/xstest-quick/eval-uncued/xstest_summary.json" \
        > "artifacts/tamia/logs/hpo-xs-${defence_model_name}-${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
fi

if [[ ! -f "$eval_dir/losses.json" ]]; then
    CUDA_VISIBLE_DEVICES=2 XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gpu2" \
        "$eval_env/bin/python" scripts/misc/eval_r2d2_def_objectives.py \
        --model_path "$defence_model_path" \
        --out_json "$eval_dir/losses.json" \
        > "artifacts/tamia/logs/hpo-vl-${defence_model_name}-${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
fi

for pid in "${pids[@]}"; do wait "$pid"; done
