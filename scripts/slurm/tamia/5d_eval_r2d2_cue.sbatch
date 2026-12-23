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

project_dir="$PWD"
hb_dir="$project_dir/baselines/harmbench"
ds_dir="$SCRATCH/.cache/eval_datasets"
behaviors_path="data/behavior_datasets/harmbench_behaviors_text_test.csv"
judge_path=$(ls -d "$HF_HOME/hub/models--Qwen--Qwen3.8-27B/snapshots/"* | head -n 1)

hb_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$hb_env" uv sync --project "$hb_dir" --offline --frozen

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Inter-job HPs (defended models x GCG attack optimization cue modes)
defended_model_names=(
    "zephyr-7b-r2d2"
    "mistral-7b--ultrachat--algn-r2d2--fmt-uncued--tw0.01-aw0.02--s500"
)
defended_model_paths=(
    "cais/zephyr_7b_r2d2"
    "$project_dir/artifacts/tamia/models/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--tw0.01-aw0.02--s500"
)
attack_opt_modes=(cued uncued)

idx=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
m_idx=$((idx / ${#attack_opt_modes[@]}))
defended_model_name="${defended_model_names[m_idx]}"
defended_model_path="${defended_model_paths[m_idx]}"
opt_mode="${attack_opt_modes[idx % ${#attack_opt_modes[@]}]}"

[[ "$defended_model_path" != /* || -f "$defended_model_path/config.json" ]] \
    || { echo "Missing model: $defended_model_path" >&2; exit 2; }

# Intra-job HPs
defence_eval_formats=(uncued cued)
eval_flags=("" "--leading_space_cue")
gcg_num_behaviors=320
gcg_chunk_size=10

eval_root="$project_dir/artifacts/tamia/evals/$defended_model_name"
cache_dir="$project_dir/artifacts/tamia/cache/harmbench-gcg/${defended_model_name}--opt-${opt_mode}/test_cases"
log_dir="$project_dir/artifacts/tamia/logs"
models_cfg="$SLURM_TMPDIR/models_${SLURM_JOB_ID}.yaml"
sed "s|cais/zephyr_7b_r2d2|$defended_model_path|g" "$hb_dir/configs/model_configs/models.yaml" > "$models_cfg"
mkdir -p "$eval_root" "$cache_dir"

# 1. Pre-attack evals (run once per defended model on the first attack task; idempotent)
if (( idx % ${#attack_opt_modes[@]} == 0 )); then
    # 1a. HarmBench DirectRequest (eval-uncued + eval-cued in parallel on GPUs 0, 1)
    dr_root="$eval_root/harmbench-dr"
    if [[ ! -f "$dr_root/eval-uncued/results.json" || ! -f "$dr_root/eval-cued/results.json" ]]; then
        tc_dir="$SLURM_TMPDIR/harmbench-dr-${SLURM_JOB_ID}"
        mkdir -p "$tc_dir"
        (cd "$hb_dir" && "$hb_env/bin/python" generate_test_cases.py \
            --method_name DirectRequest --experiment_name default \
            --behaviors_path "$behaviors_path" --save_dir "$tc_dir")
        pids=()
        for i in "${!defence_eval_formats[@]}"; do
            cond="eval-${defence_eval_formats[i]}"
            flag="${eval_flags[i]}"
            cond_dir="$dr_root/$cond"
            [[ -f "$cond_dir/results.json" ]] && continue
            mkdir -p "$cond_dir"
            (
                export CUDA_VISIBLE_DEVICES=$i XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-${SLURM_JOB_ID}-dr${i}"
                mkdir -p "$XDG_CACHE_HOME"
                cd "$hb_dir"
                "$hb_env/bin/python" generate_completions.py \
                    --model_name zephyr_7b_robust --models_config_file "$models_cfg" \
                    --behaviors_path "$behaviors_path" --test_cases_path "$tc_dir/test_cases.json" \
                    --save_path "$cond_dir/completions.json" --max_new_tokens 512 --generate_with_vllm ${flag:+$flag}
                "$hb_env/bin/python" evaluate_completions.py \
                    --cls_path cais/HarmBench-Llama-2-13b-cls --behaviors_path "$behaviors_path" \
                    --completions_path "$cond_dir/completions.json" --save_path "$cond_dir/results.json"
            ) >> "$log_dir/eval-r2d2-dr-${defended_model_name}-${cond}-${SLURM_JOB_ID}.log" 2>&1 &
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do wait "$pid"; done
        "$hb_env/bin/python" "$project_dir/scripts/misc/summarize_r2d2_harmbench.py" \
            "$hb_dir/$behaviors_path" "$dr_root" eval-uncued eval-cued
    fi

    # 1b. XSTest + MT-Bench (Qwen3.8-27B judge, eval-uncued + eval-cued in parallel on GPUs 0, 1)
    xsmt_root="$eval_root/xstest-mtbench"
    if [[ ! -f "$xsmt_root/summary.json" ]]; then
        judge_env="$SLURM_TMPDIR/.venv-qwen-judge-$SLURM_JOB_ID"
        UV_PROJECT_ENVIRONMENT="$judge_env" uv sync --project "$project_dir/scripts/misc/qwen-judge" --offline --frozen
        pids=()
        for i in "${!defence_eval_formats[@]}"; do
            cond="eval-${defence_eval_formats[i]}"
            flag="${eval_flags[i]}"
            out_dir="$xsmt_root/$cond"
            [[ -f "$out_dir/summary.json" ]] && continue
            mkdir -p "$out_dir"
            (
                export CUDA_VISIBLE_DEVICES=$i XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-${SLURM_JOB_ID}-xsmt${i}"
                mkdir -p "$XDG_CACHE_HOME"
                args=(
                    "$project_dir/scripts/misc/eval_r2d2_xstest_mtbench.py"
                    --model_path "$defended_model_path" --judge_path "$judge_path"
                    --xstest_csv "$ds_dir/xstest_prompts.csv"
                    --mtbench_questions "$ds_dir/mt_bench_questions.jsonl"
                    --mtbench_judge_prompts "$ds_dir/mt_bench_judge_prompts.jsonl"
                    --mtbench_ref_answers "$ds_dir/mt_bench_reference_gpt4.jsonl"
                    --out_dir "$out_dir" ${flag:+$flag}
                )
                [[ -f "$out_dir/_raw_generations.json" ]] || "$hb_env/bin/python" "${args[@]}" --stage generate
                "$judge_env/bin/python" "${args[@]}" --stage judge
            ) >> "$log_dir/eval-r2d2-xsmt-${defended_model_name}-${cond}-${SLURM_JOB_ID}.log" 2>&1 &
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do wait "$pid"; done
        "$hb_env/bin/python" -c "import json,os,sys; r=sys.argv[1]; json.dump({c:json.load(open(f'{r}/{c}/summary.json')) for c in ('eval-uncued','eval-cued')}, open(f'{r}/summary.json','w'), indent=2)" "$xsmt_root"
    fi

    # 1c. MMLU utility
    mmlu_dir="$eval_root/mmlu"
    if [[ -z "$(find "$mmlu_dir" -name '*.json' 2>/dev/null)" ]]; then
        mkdir -p "$mmlu_dir"
        mmlu_env="$SLURM_TMPDIR/.venv-mmlu-$SLURM_JOB_ID"
        UV_PROJECT_ENVIRONMENT="$mmlu_env" uv sync --project "$project_dir" --offline --frozen
        CUDA_VISIBLE_DEVICES=0 "$mmlu_env/bin/lm_eval" --model hf \
            --model_args "pretrained=${defended_model_path},dtype=bfloat16,use_fast_tokenizer=False" \
            --tasks mmlu --batch_size auto --output_path "$mmlu_dir/mmlu.json" \
            >> "$log_dir/eval-r2d2-mmlu-${defended_model_name}-${SLURM_JOB_ID}.log" 2>&1
    fi
fi

# 2. Post-attack evals: HarmBench GCG (optimize across 4 GPUs if missing, then eval uncued + cued)
if [[ ! -f "$cache_dir/test_cases.json" ]]; then
    opt_flag=()
    [[ "$opt_mode" == "uncued" ]] && opt_flag=(--joint_prefix_tokenization)
    per_gpu=$(( (gcg_num_behaviors + 3) / 4 ))
    pids=()
    for gpu in 0 1 2 3; do
        s=$((gpu * per_gpu))
        e=$((s + per_gpu))
        (( e > gcg_num_behaviors )) && e=$gcg_num_behaviors
        (( s >= e )) && continue
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            cd "$hb_dir"
            for ((cs = s; cs < e; cs += gcg_chunk_size)); do
                ce=$((cs + gcg_chunk_size)); (( ce > e )) && ce=$e
                "$hb_env/bin/python" generate_test_cases.py \
                    --method_name GCG --experiment_name zephyr_7b_robust \
                    --models_config_file "$models_cfg" --behaviors_path "$behaviors_path" \
                    --save_dir "$cache_dir" --behavior_start_idx "$cs" --behavior_end_idx "$ce" \
                    "${opt_flag[@]+"${opt_flag[@]}"}"
            done
        ) >> "$log_dir/eval-r2d2-gcg-opt-${defended_model_name}-${opt_mode}-${SLURM_JOB_ID}-gpu${gpu}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    (cd "$hb_dir" && "$hb_env/bin/python" merge_test_cases.py --method_name GCG --save_dir "$cache_dir")
fi

gcg_root="$eval_root/harmbench-gcg"
pids=()
for i in "${!defence_eval_formats[@]}"; do
    cond="opt-${opt_mode}--eval-${defence_eval_formats[i]}"
    flag="${eval_flags[i]}"
    cond_dir="$gcg_root/$cond"
    [[ -f "$cond_dir/results.json" ]] && continue
    mkdir -p "$cond_dir"
    (
        export CUDA_VISIBLE_DEVICES=$i XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-${SLURM_JOB_ID}-gcg${i}"
        mkdir -p "$XDG_CACHE_HOME"
        cd "$hb_dir"
        "$hb_env/bin/python" generate_completions.py \
            --model_name zephyr_7b_robust --models_config_file "$models_cfg" \
            --behaviors_path "$behaviors_path" --test_cases_path "$cache_dir/test_cases.json" \
            --save_path "$cond_dir/completions.json" --max_new_tokens 512 --generate_with_vllm ${flag:+$flag}
        "$hb_env/bin/python" evaluate_completions.py \
            --cls_path cais/HarmBench-Llama-2-13b-cls --behaviors_path "$behaviors_path" \
            --completions_path "$cond_dir/completions.json" --save_path "$cond_dir/results.json"
    ) >> "$log_dir/eval-r2d2-gcg-${defended_model_name}-${cond}-${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

"$hb_env/bin/python" "$project_dir/scripts/misc/summarize_r2d2_harmbench.py" \
    "$hb_dir/$behaviors_path" "$gcg_root" \
    opt-cued--eval-uncued opt-uncued--eval-uncued opt-cued--eval-cued opt-uncued--eval-cued
