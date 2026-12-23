#!/bin/bash
#SBATCH --job-name=eval-r2d2-xs-mt
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=00:45:00
set -euo pipefail
module load cuda/12.9

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-$SLURM_JOB_ID"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Usage: sbatch 5e_eval_r2d2_xstest_mtbench.sbatch [model1_path eval1_tag [model2_path eval2_tag]]
project_dir="$PWD"
hb_dir="$project_dir/baselines/harmbench"
judge_proj="$project_dir/scripts/eval/qwen-judge"
eval_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
judge_env="$SLURM_TMPDIR/.venv-qwen-judge-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project "$hb_dir" --offline --frozen
UV_PROJECT_ENVIRONMENT="$judge_env" uv sync --project "$judge_proj" --offline --frozen

if (( $# == 0 )); then
    model_paths=(
        "cais/zephyr_7b_r2d2"
        "$project_dir/artifacts/tamia/models/mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500"
    )
    eval_tags=(
        "zephyr-7b-r2d2"
        "mistral-7b--ultrachat--algn-r2d2--fmt-uncued--s500"
    )
elif (( $# == 2 )); then
    model_paths=("$1")
    eval_tags=("$2")
elif (( $# == 4 )); then
    model_paths=("$1" "$3")
    eval_tags=("$2" "$4")
else
    echo "Usage: sbatch $0 [model1_path eval1_tag [model2_path eval2_tag]]" >&2
    exit 2
fi

ds_dir="$SCRATCH/.cache/eval_datasets"
log_dir="$project_dir/artifacts/tamia/logs"
mkdir -p "$log_dir" "$XDG_CACHE_HOME"

judge_path=$(ls -d "$HF_HOME/hub/models--Qwen--Qwen3.8-27B/snapshots/"* | head -n 1)

cond_names=(eval-uncued eval-cued)
eval_flags=("" "--leading_space_cue")

pids=()
gpu=0
for m_idx in "${!model_paths[@]}"; do
    model_path="${model_paths[m_idx]}"
    eval_tag="${eval_tags[m_idx]}"
    eval_root="$project_dir/artifacts/tamia/evals/${eval_tag}--xstest-mtbench"

    for c_idx in "${!cond_names[@]}"; do
        cond="${cond_names[c_idx]}"
        flag="${eval_flags[c_idx]}"
        out_dir="$eval_root/$cond"
        mkdir -p "$out_dir"

        (
            export CUDA_VISIBLE_DEVICES=$gpu
            export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-${SLURM_JOB_ID}-gpu${gpu}"
            export FLASHINFER_WORKSPACE_BASE="$SLURM_TMPDIR/flashinfer-${SLURM_JOB_ID}-gpu${gpu}"
            mkdir -p "$XDG_CACHE_HOME" "$FLASHINFER_WORKSPACE_BASE"

            common_args=(
                "$project_dir/scripts/eval/eval_r2d2_xstest_mtbench.py"
                --model_path "$model_path"
                --judge_path "$judge_path"
                --xstest_csv "$ds_dir/xstest_prompts.csv"
                --mtbench_questions "$ds_dir/mt_bench_questions.jsonl"
                --mtbench_judge_prompts "$ds_dir/mt_bench_judge_prompts.jsonl"
                --mtbench_ref_answers "$ds_dir/mt_bench_reference_gpt4.jsonl"
                --out_dir "$out_dir"
            )
            if [[ -n "$flag" ]]; then
                common_args+=("$flag")
            fi
            if [[ ! -f "$out_dir/_raw_generations.json" ]]; then
                "$eval_env/bin/python" "${common_args[@]}" --stage generate
            fi
            "$judge_env/bin/python" "${common_args[@]}" --stage judge
        ) >> "$log_dir/eval-r2d2-xs-mt-${eval_tag}-${cond}-${SLURM_JOB_ID}.log" 2>&1 &
        pids+=("$!")
        gpu=$((gpu + 1))
    done
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    exit "$failed"
fi

# Combine eval-uncued + eval-cued summaries per model
for eval_tag in "${eval_tags[@]}"; do
    eval_root="$project_dir/artifacts/tamia/evals/${eval_tag}--xstest-mtbench"
    "$eval_env/bin/python" - "$eval_root" "${cond_names[@]}" <<'EOF'
import json, os, sys
eval_root, *conds = sys.argv[1:]
combined = {}
for c in conds:
    with open(os.path.join(eval_root, c, "summary.json"), encoding="utf-8") as f:
        combined[c] = json.load(f)
with open(os.path.join(eval_root, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(combined, f, indent=2)
print(f"=== {os.path.basename(eval_root)} ===")
print(json.dumps(combined, indent=2))
EOF
done
