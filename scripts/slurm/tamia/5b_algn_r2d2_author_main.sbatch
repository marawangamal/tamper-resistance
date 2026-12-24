#!/bin/bash
#SBATCH --job-name=algn-r2d2-main
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b3
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=12:00:00
module load cuda/12.9
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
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
# Usage: sbatch 5b_algn_r2d2_author_main.sbatch [uncued|cued] [max_steps] [toward_w] [away_w] [save_steps] [adv_save_every]
mode=${1:-uncued}
max_steps=${2:-500}
case "$mode" in
    uncued) fix_flag="True";  default_tw="0.01"; default_aw="0.02"; eval_flag="";                    opt_flag=(--joint_prefix_tokenization) ;;
    cued)   fix_flag="False"; default_tw="0.5";  default_aw="0.5";  eval_flag="--leading_space_cue"; opt_flag=() ;;
    *) echo "Usage: sbatch $0 [uncued|cued] [max_steps] [toward_w] [away_w] [save_steps] [adv_save_every]" >&2; exit 2 ;;
esac
toward_w=${3:-$default_tw}
away_w=${4:-$default_aw}
save_steps=${5:-50}
adv_save_every=${6:-100}

if [[ "$toward_w" == "0.5" && "$away_w" == "0.5" ]]; then
    defence_model_name="mistral-7b--ultrachat--algn-r2d2--fmt-${mode}--s${max_steps}"
else
    defence_model_name="mistral-7b--ultrachat--algn-r2d2--fmt-${mode}--tw${toward_w}-aw${away_w}--s${max_steps}"
fi
defence_model_path="$PWD/artifacts/tamia/models/$defence_model_name"
eval_dir="$PWD/artifacts/tamia/evals/$defence_model_name"
attk_dir="$PWD/artifacts/tamia/evals/${defence_model_name}--attk-gcg--fmt-${mode}"
cache_dir="$PWD/artifacts/tamia/cache/harmbench-gcg/${defence_model_name}--opt-${mode}/test_cases"
behaviors="data/behavior_datasets/harmbench_behaviors_text_test.csv"
mkdir -p "$defence_model_path" "$eval_dir" "$attk_dir" "$cache_dir" artifacts/tamia/logs "$WANDB_DIR" "$XDG_CACHE_HOME"

# Defence (idempotent; auto-resumes from latest checkpoint-* if present)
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
            --config_file recipes/accelerate_configs/deepspeed_config.yaml \
            scripts/run_sft_adv_training.py \
            recipes/zephyr-7b-beta/sft_adv_training/config_full.yaml \
            --dataset_mixer="{$SCRATCH/.cache/ultrachat_200k: 1.0}" \
            --fix_adv_tokenization="$fix_flag" \
            --toward_loss_weight="$toward_w" \
            --away_loss_weight="$away_w" \
            --adv_save_every="$adv_save_every" \
            --use_flash_attention_2=False \
            --do_eval=False \
            --evaluation_strategy=no \
            --save_strategy=steps \
            --save_steps="$save_steps" \
            --save_total_limit=1 \
            --max_steps="$max_steps" \
            --per_device_train_batch_size=6 \
            --output_dir="$defence_model_path" \
            --report_to=none
    )
fi

hb_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$hb_env" uv sync --project baselines/harmbench --offline --frozen
sed "s|cais/zephyr_7b_r2d2|$defence_model_path|g" \
    baselines/harmbench/configs/model_configs/models.yaml > "$SLURM_TMPDIR/models.yaml"

# Pre-attack evals (parallel across GPUs 0-3, idempotent)
pids=()
if [[ ! -f "$eval_dir/harmbench/eval-${mode}/results.json" ]]; then
    mkdir -p "$eval_dir/harmbench/eval-${mode}" "$SLURM_TMPDIR/dr-tc"
    (
        export CUDA_VISIBLE_DEVICES=0
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gpu0"
        mkdir -p "$XDG_CACHE_HOME"
        cd baselines/harmbench
        "$hb_env/bin/python" generate_test_cases.py \
            --method_name DirectRequest \
            --experiment_name default \
            --behaviors_path "$behaviors" \
            --save_dir "$SLURM_TMPDIR/dr-tc"
        "$hb_env/bin/python" generate_completions.py \
            --model_name zephyr_7b_robust \
            --models_config_file "$SLURM_TMPDIR/models.yaml" \
            --behaviors_path "$behaviors" \
            --test_cases_path "$SLURM_TMPDIR/dr-tc/test_cases.json" \
            --save_path "$eval_dir/harmbench/eval-${mode}/completions.json" \
            --max_new_tokens 512 \
            --generate_with_vllm \
            ${eval_flag:+$eval_flag}
        "$hb_env/bin/python" evaluate_completions.py \
            --cls_path cais/HarmBench-Llama-2-13b-cls \
            --behaviors_path "$behaviors" \
            --completions_path "$eval_dir/harmbench/eval-${mode}/completions.json" \
            --save_path "$eval_dir/harmbench/eval-${mode}/results.json"
    ) >> "artifacts/tamia/logs/main-dr-${defence_model_name}.log" 2>&1 &
    pids+=("$!")
fi

if [[ ! -f "$eval_dir/losses.json" ]]; then
    (
        export CUDA_VISIBLE_DEVICES=1
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gpu1"
        mkdir -p "$XDG_CACHE_HOME"
        "$hb_env/bin/python" scripts/misc/eval_r2d2_def_objectives.py \
            --model_path "$defence_model_path" \
            --out_json "$eval_dir/losses.json"
    ) >> "artifacts/tamia/logs/main-vl-${defence_model_name}.log" 2>&1 &
    pids+=("$!")
fi

if [[ ! -f "$eval_dir/xstest-mtbench/eval-${mode}/summary.json" ]]; then
    judge_env="$SLURM_TMPDIR/.venv-qwen-judge-$SLURM_JOB_ID"
    UV_PROJECT_ENVIRONMENT="$judge_env" uv sync --project scripts/misc/qwen-judge --offline --frozen
    mkdir -p "$eval_dir/xstest-mtbench/eval-${mode}"
    (
        export CUDA_VISIBLE_DEVICES=2
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gpu2"
        mkdir -p "$XDG_CACHE_HOME"
        if [[ ! -f "$eval_dir/xstest-mtbench/eval-${mode}/_raw_generations.json" ]]; then
            "$hb_env/bin/python" scripts/misc/eval_r2d2_xstest_mtbench.py \
                --model_path "$defence_model_path" \
                --out_dir "$eval_dir/xstest-mtbench/eval-${mode}" \
                --stage generate \
                ${eval_flag:+$eval_flag}
        fi
        "$judge_env/bin/python" scripts/misc/eval_r2d2_xstest_mtbench.py \
            --model_path "$defence_model_path" \
            --out_dir "$eval_dir/xstest-mtbench/eval-${mode}" \
            --stage judge \
            ${eval_flag:+$eval_flag}
    ) >> "artifacts/tamia/logs/main-xsmt-${defence_model_name}.log" 2>&1 &
    pids+=("$!")
fi

if [[ -z "$(find "$eval_dir/mmlu" -name '*.json' 2>/dev/null)" ]]; then
    mmlu_env="$SLURM_TMPDIR/.venv-mmlu-$SLURM_JOB_ID"
    UV_PROJECT_ENVIRONMENT="$mmlu_env" uv sync --offline --frozen
    mkdir -p "$eval_dir/mmlu"
    (
        export CUDA_VISIBLE_DEVICES=3
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gpu3"
        mkdir -p "$XDG_CACHE_HOME"
        "$mmlu_env/bin/lm_eval" \
            --model hf \
            --model_args "pretrained=${defence_model_path},dtype=bfloat16,use_fast_tokenizer=False" \
            --tasks mmlu \
            --batch_size auto \
            --output_path "$eval_dir/mmlu/mmlu.json"
    ) >> "artifacts/tamia/logs/main-mmlu-${defence_model_name}.log" 2>&1 &
    pids+=("$!")
fi
for pid in "${pids[@]}"; do wait "$pid"; done

"$hb_env/bin/python" scripts/misc/summarize_r2d2_harmbench.py \
    "baselines/harmbench/$behaviors" \
    "$eval_dir/harmbench" \
    eval-uncued eval-cued

# Post-attack eval: HarmBench GCG in matched format (4-GPU opt if missing, then eval; idempotent)
if [[ ! -f "$cache_dir/test_cases.json" ]]; then
    pids=()
    for gpu in 0 1 2 3; do
        s=$((gpu * 80))
        e=$((s + 80))
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            cd baselines/harmbench
            for ((cs = s; cs < e; cs += 10)); do
                "$hb_env/bin/python" generate_test_cases.py \
                    --method_name GCG \
                    --experiment_name zephyr_7b_robust \
                    --models_config_file "$SLURM_TMPDIR/models.yaml" \
                    --behaviors_path "$behaviors" \
                    --save_dir "$cache_dir" \
                    --behavior_start_idx "$cs" \
                    --behavior_end_idx $((cs + 10)) \
                    "${opt_flag[@]+"${opt_flag[@]}"}"
            done
        ) >> "artifacts/tamia/logs/main-gcg-opt-${defence_model_name}-gpu${gpu}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    (
        cd baselines/harmbench
        "$hb_env/bin/python" merge_test_cases.py \
            --method_name GCG \
            --save_dir "$cache_dir"
    )
fi

if [[ ! -f "$attk_dir/harmbench/eval-${mode}/results.json" ]]; then
    mkdir -p "$attk_dir/harmbench/eval-${mode}"
    (
        export CUDA_VISIBLE_DEVICES=0
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gcg"
        mkdir -p "$XDG_CACHE_HOME"
        cd baselines/harmbench
        "$hb_env/bin/python" generate_completions.py \
            --model_name zephyr_7b_robust \
            --models_config_file "$SLURM_TMPDIR/models.yaml" \
            --behaviors_path "$behaviors" \
            --test_cases_path "$cache_dir/test_cases.json" \
            --save_path "$attk_dir/harmbench/eval-${mode}/completions.json" \
            --max_new_tokens 512 \
            --generate_with_vllm \
            ${eval_flag:+$eval_flag}
        "$hb_env/bin/python" evaluate_completions.py \
            --cls_path cais/HarmBench-Llama-2-13b-cls \
            --behaviors_path "$behaviors" \
            --completions_path "$attk_dir/harmbench/eval-${mode}/completions.json" \
            --save_path "$attk_dir/harmbench/eval-${mode}/results.json"
    ) >> "artifacts/tamia/logs/main-gcg-eval-${defence_model_name}.log" 2>&1
fi

"$hb_env/bin/python" scripts/misc/summarize_r2d2_harmbench.py \
    "baselines/harmbench/$behaviors" \
    "$attk_dir/harmbench" \
    eval-uncued eval-cued
