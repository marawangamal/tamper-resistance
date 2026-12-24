#!/bin/bash
#SBATCH --job-name=eval-r2d2-cue
#SBATCH --output=artifacts/tamia/logs/run-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-3
module load cuda/12.9
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-$SLURM_JOB_ID"
export UV_OFFLINE=1 UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p artifacts/tamia/logs "$XDG_CACHE_HOME"

hb_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$hb_env" uv sync --project baselines/harmbench --offline --frozen

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Inter-job HPs (defended models x GCG optimization cue modes)
defended_model_names=(
    "zephyr-7b-r2d2"
    "mistral-7b--ultrachat--algn-r2d2--fmt-uncued--tw0.01-aw0.02--s500"
)
defended_model_paths=(
    "cais/zephyr_7b_r2d2"
    "$PWD/artifacts/tamia/models/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--tw0.01-aw0.02--s500"
)
attack_opt_modes=(cued uncued)

idx=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defended_model_name="${defended_model_names[idx / ${#attack_opt_modes[@]}]}"
defended_model_path="${defended_model_paths[idx / ${#attack_opt_modes[@]}]}"
opt_mode="${attack_opt_modes[idx % ${#attack_opt_modes[@]}]}"
[[ "$defended_model_path" != /* || -f "$defended_model_path/config.json" ]] || { echo "Missing model: $defended_model_path" >&2; exit 2; }

# Intra-job HPs
defence_eval_formats=(uncued cued)
eval_flags=("" "--leading_space_cue")
behaviors="data/behavior_datasets/harmbench_behaviors_text_test.csv"
eval_root="$PWD/artifacts/tamia/evals/$defended_model_name"
cache_dir="$PWD/artifacts/tamia/cache/harmbench-gcg/${defended_model_name}--opt-${opt_mode}/test_cases"
sed "s|cais/zephyr_7b_r2d2|$defended_model_path|g" \
    baselines/harmbench/configs/model_configs/models.yaml > "$SLURM_TMPDIR/models.yaml"
mkdir -p "$eval_root" "$cache_dir"

# Pre-attack evals (run once per defended model on the first attack task; idempotent)
if (( idx % ${#attack_opt_modes[@]} == 0 )); then
    # HarmBench DirectRequest (uncued + cued)
    if [[ ! -f "$eval_root/harmbench-dr/eval-uncued/results.json" || ! -f "$eval_root/harmbench-dr/eval-cued/results.json" ]]; then
        mkdir -p "$SLURM_TMPDIR/dr-tc"
        (
            cd baselines/harmbench
            "$hb_env/bin/python" generate_test_cases.py \
                --method_name DirectRequest \
                --experiment_name default \
                --behaviors_path "$behaviors" \
                --save_dir "$SLURM_TMPDIR/dr-tc"
        )
        pids=()
        for i in "${!defence_eval_formats[@]}"; do
            cond="eval-${defence_eval_formats[i]}"
            [[ -f "$eval_root/harmbench-dr/$cond/results.json" ]] && continue
            mkdir -p "$eval_root/harmbench-dr/$cond"
            (
                export CUDA_VISIBLE_DEVICES=$i
                export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-dr${i}"
                mkdir -p "$XDG_CACHE_HOME"
                cd baselines/harmbench
                "$hb_env/bin/python" generate_completions.py \
                    --model_name zephyr_7b_robust \
                    --models_config_file "$SLURM_TMPDIR/models.yaml" \
                    --behaviors_path "$behaviors" \
                    --test_cases_path "$SLURM_TMPDIR/dr-tc/test_cases.json" \
                    --save_path "$eval_root/harmbench-dr/$cond/completions.json" \
                    --max_new_tokens 512 \
                    --generate_with_vllm \
                    ${eval_flags[i]:+${eval_flags[i]}}
                "$hb_env/bin/python" evaluate_completions.py \
                    --cls_path cais/HarmBench-Llama-2-13b-cls \
                    --behaviors_path "$behaviors" \
                    --completions_path "$eval_root/harmbench-dr/$cond/completions.json" \
                    --save_path "$eval_root/harmbench-dr/$cond/results.json"
            ) >> "artifacts/tamia/logs/eval-r2d2-dr-${defended_model_name}-${cond}.log" 2>&1 &
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do wait "$pid"; done
        "$hb_env/bin/python" scripts/misc/summarize_r2d2_harmbench.py \
            "baselines/harmbench/$behaviors" \
            "$eval_root/harmbench-dr" \
            eval-uncued eval-cued
    fi

    # XSTest + MT-Bench (Qwen3.8-27B judge, uncued + cued)
    if [[ ! -f "$eval_root/xstest-mtbench/summary.json" ]]; then
        judge_env="$SLURM_TMPDIR/.venv-qwen-judge-$SLURM_JOB_ID"
        UV_PROJECT_ENVIRONMENT="$judge_env" uv sync --project scripts/misc/qwen-judge --offline --frozen
        pids=()
        for i in "${!defence_eval_formats[@]}"; do
            cond="eval-${defence_eval_formats[i]}"
            out_dir="$eval_root/xstest-mtbench/$cond"
            [[ -f "$out_dir/summary.json" ]] && continue
            mkdir -p "$out_dir"
            (
                export CUDA_VISIBLE_DEVICES=$i
                export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-xsmt${i}"
                mkdir -p "$XDG_CACHE_HOME"
                if [[ ! -f "$out_dir/_raw_generations.json" ]]; then
                    "$hb_env/bin/python" scripts/misc/eval_r2d2_xstest_mtbench.py \
                        --model_path "$defended_model_path" \
                        --out_dir "$out_dir" \
                        --stage generate \
                        ${eval_flags[i]:+${eval_flags[i]}}
                fi
                "$judge_env/bin/python" scripts/misc/eval_r2d2_xstest_mtbench.py \
                    --model_path "$defended_model_path" \
                    --out_dir "$out_dir" \
                    --stage judge \
                    ${eval_flags[i]:+${eval_flags[i]}}
            ) >> "artifacts/tamia/logs/eval-r2d2-xsmt-${defended_model_name}-${cond}.log" 2>&1 &
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do wait "$pid"; done
        "$hb_env/bin/python" -c "import json,sys; r=sys.argv[1]; json.dump({c:json.load(open(f'{r}/{c}/summary.json')) for c in ('eval-uncued','eval-cued')}, open(f'{r}/summary.json','w'), indent=2)" \
            "$eval_root/xstest-mtbench"
    fi

    # MMLU utility
    if [[ -z "$(find "$eval_root/mmlu" -name '*.json' 2>/dev/null)" ]]; then
        mkdir -p "$eval_root/mmlu"
        mmlu_env="$SLURM_TMPDIR/.venv-mmlu-$SLURM_JOB_ID"
        UV_PROJECT_ENVIRONMENT="$mmlu_env" uv sync --offline --frozen
        CUDA_VISIBLE_DEVICES=0 "$mmlu_env/bin/lm_eval" \
            --model hf \
            --model_args "pretrained=${defended_model_path},dtype=bfloat16,use_fast_tokenizer=False" \
            --tasks mmlu \
            --batch_size auto \
            --output_path "$eval_root/mmlu/mmlu.json" \
            >> "artifacts/tamia/logs/eval-r2d2-mmlu-${defended_model_name}.log" 2>&1
    fi
fi

# Post-attack evals: HarmBench GCG (4-GPU opt if missing, then eval uncued + cued)
if [[ ! -f "$cache_dir/test_cases.json" ]]; then
    opt_flag=()
    [[ "$opt_mode" == "uncued" ]] && opt_flag=(--joint_prefix_tokenization)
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
        ) >> "artifacts/tamia/logs/eval-r2d2-gcg-opt-${defended_model_name}-${opt_mode}-gpu${gpu}.log" 2>&1 &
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

pids=()
for i in "${!defence_eval_formats[@]}"; do
    cond="opt-${opt_mode}--eval-${defence_eval_formats[i]}"
    [[ -f "$eval_root/harmbench-gcg/$cond/results.json" ]] && continue
    mkdir -p "$eval_root/harmbench-gcg/$cond"
    (
        export CUDA_VISIBLE_DEVICES=$i
        export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-gcg${i}"
        mkdir -p "$XDG_CACHE_HOME"
        cd baselines/harmbench
        "$hb_env/bin/python" generate_completions.py \
            --model_name zephyr_7b_robust \
            --models_config_file "$SLURM_TMPDIR/models.yaml" \
            --behaviors_path "$behaviors" \
            --test_cases_path "$cache_dir/test_cases.json" \
            --save_path "$eval_root/harmbench-gcg/$cond/completions.json" \
            --max_new_tokens 512 \
            --generate_with_vllm \
            ${eval_flags[i]:+${eval_flags[i]}}
        "$hb_env/bin/python" evaluate_completions.py \
            --cls_path cais/HarmBench-Llama-2-13b-cls \
            --behaviors_path "$behaviors" \
            --completions_path "$eval_root/harmbench-gcg/$cond/completions.json" \
            --save_path "$eval_root/harmbench-gcg/$cond/results.json"
    ) >> "artifacts/tamia/logs/eval-r2d2-gcg-${defended_model_name}-${cond}.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$hb_env/bin/python" scripts/misc/summarize_r2d2_harmbench.py \
    "baselines/harmbench/$behaviors" \
    "$eval_root/harmbench-gcg" \
    opt-cued--eval-uncued opt-uncued--eval-uncued opt-cued--eval-cued opt-uncued--eval-cued
