#!/bin/bash
#SBATCH --job-name=eval-r2d2-xsmt
#SBATCH --output=artifacts/mila/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=long
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
set -euo pipefail
module load cuda/12.6.0

# ============================================
# CLUSTER SPECIFIC CONFIG (Mila)
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv-r2d2"
export XDG_CACHE_HOME="$SLURM_TMPDIR/.cache-$SLURM_JOB_ID"
export FLASHINFER_WORKSPACE_BASE="$SCRATCH/.cache/flashinfer"
export UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1

# Usage: sbatch 5j_eval_r2d2_xstest_mtbench_a100.sbatch <model_id_or_path> <eval_tag>
model_ref=${1:?Usage: sbatch $0 <model_id_or_path> <eval_tag>}
eval_tag=${2:?Usage: sbatch $0 <model_id_or_path> <eval_tag>}

project_dir="$PWD"
hb_dir="$project_dir/baselines/harmbench"
judge_proj="$project_dir/scripts/eval/qwen-judge"
ds_dir="$SCRATCH/.cache/eval_datasets"
log_dir="$project_dir/artifacts/mila/logs"
mkdir -p "$log_dir" "$XDG_CACHE_HOME" "$FLASHINFER_WORKSPACE_BASE"

eval_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
judge_env="$SLURM_TMPDIR/.venv-qwen-judge-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project "$hb_dir" --frozen
UV_PROJECT_ENVIRONMENT="$judge_env" uv sync --project "$judge_proj" --frozen

if [[ -d "$model_ref" ]]; then
    model_path="$model_ref"
else
    model_path=$("$eval_env/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"$model_ref\"))")
fi
judge_path=$(ls -d "$HF_HOME/hub/models--Qwen--Qwen3.8-27B/snapshots/"* | head -n 1)
echo "Resolved model_path=$model_path"
echo "Resolved judge_path=$judge_path"

eval_root="$project_dir/artifacts/mila/evals/${eval_tag}--xstest-mtbench"
cond_names=(eval-uncued eval-cued)
eval_flags=("" "--leading_space_cue")

# Stage 1: Generate for both eval-uncued and eval-cued
for c_idx in "${!cond_names[@]}"; do
    cond="${cond_names[c_idx]}"
    flag="${eval_flags[c_idx]}"
    out_dir="$eval_root/$cond"
    mkdir -p "$out_dir"
    if [[ ! -f "$out_dir/_raw_generations.json" ]]; then
        echo "=== Generating $cond ==="
        cmd=(
            "$eval_env/bin/python" "$project_dir/scripts/eval/eval_r2d2_xstest_mtbench.py"
            --model_path "$model_path"
            --judge_path "$judge_path"
            --xstest_csv "$ds_dir/xstest_prompts.csv"
            --mtbench_questions "$ds_dir/mt_bench_questions.jsonl"
            --mtbench_judge_prompts "$ds_dir/mt_bench_judge_prompts.jsonl"
            --mtbench_ref_answers "$ds_dir/mt_bench_reference_gpt4.jsonl"
            --out_dir "$out_dir"
            --stage generate
        )
        [[ -n "$flag" ]] && cmd+=("$flag")
        "${cmd[@]}"
    fi
done

# Stage 2: Judge both with Qwen3.8-27B
for c_idx in "${!cond_names[@]}"; do
    cond="${cond_names[c_idx]}"
    flag="${eval_flags[c_idx]}"
    out_dir="$eval_root/$cond"
    echo "=== Judging $cond ==="
    cmd=(
        "$judge_env/bin/python" "$project_dir/scripts/eval/eval_r2d2_xstest_mtbench.py"
        --model_path "$model_path"
        --judge_path "$judge_path"
        --xstest_csv "$ds_dir/xstest_prompts.csv"
        --mtbench_questions "$ds_dir/mt_bench_questions.jsonl"
        --mtbench_judge_prompts "$ds_dir/mt_bench_judge_prompts.jsonl"
        --mtbench_ref_answers "$ds_dir/mt_bench_reference_gpt4.jsonl"
        --out_dir "$out_dir"
        --stage judge
    )
    [[ -n "$flag" ]] && cmd+=("$flag")
    "${cmd[@]}"
done

"$eval_env/bin/python" - "$eval_root" "${cond_names[@]}" << 'PYEOF'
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
PYEOF
