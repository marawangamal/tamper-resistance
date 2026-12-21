#!/bin/bash
#SBATCH --job-name=eval-r2d2-gcg-opt
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=02:55:00
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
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
# Usage: sbatch 5a_eval_r2d2_gcg_opt.sbatch [cued|uncued] [start_idx] [end_idx] [chunk_size] [model_path] [run_tag]
opt_mode=${1:-cued}
start_idx=${2:-0}
end_idx=${3:-320}
chunk_size=${4:-10}
model_path=${5:-cais/zephyr_7b_r2d2}
run_tag=${6:-zephyr_7b_robust}

extra_args=()
case "$opt_mode" in
    cued)
        ;;
    uncued)
        extra_args=(--joint_prefix_tokenization)
        ;;
    *)
        echo "Usage: sbatch $0 [cued|uncued] [start_idx] [end_idx] [chunk_size]" >&2
        exit 2
        ;;
esac

project_dir="$PWD"
hb_dir="$project_dir/baselines/harmbench"
eval_env="$SLURM_TMPDIR/.venv-harmbench-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --project "$hb_dir" --offline --frozen

save_dir="$project_dir/artifacts/tamia/cache/harmbench-gcg/${run_tag}--opt-${opt_mode}/test_cases"
log_dir="$project_dir/artifacts/tamia/logs"
mkdir -p "$save_dir" "$log_dir" "$XDG_CACHE_HOME"

models_cfg="$SLURM_TMPDIR/models_${SLURM_JOB_ID}.yaml"
sed "s|cais/zephyr_7b_r2d2|$model_path|g" "$hb_dir/configs/model_configs/models.yaml" > "$models_cfg"

behaviors_path="data/behavior_datasets/harmbench_behaviors_text_test.csv"
total=$((end_idx - start_idx))
per_gpu=$(( (total + 3) / 4 ))

# Run 4 shards concurrently (1 GPU per shard), saving every chunk_size behaviors.
pids=()
for gpu in 0 1 2 3; do
    shard_start=$((start_idx + gpu * per_gpu))
    shard_end=$((shard_start + per_gpu))
    if (( shard_start >= end_idx )); then
        continue
    fi
    if (( shard_end > end_idx )); then
        shard_end=$end_idx
    fi
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        cd "$hb_dir"
        for ((c_start = shard_start; c_start < shard_end; c_start += chunk_size)); do
            c_end=$((c_start + chunk_size))
            if (( c_end > shard_end )); then
                c_end=$shard_end
            fi
            "$eval_env/bin/python" generate_test_cases.py \
                --method_name GCG \
                --experiment_name zephyr_7b_robust \
                --models_config_file "$models_cfg" \
                --behaviors_path "$behaviors_path" \
                --save_dir "$save_dir" \
                --behavior_start_idx "$c_start" \
                --behavior_end_idx "$c_end" \
                "${extra_args[@]+"${extra_args[@]}"}"
        done
    ) >> "$log_dir/eval-r2d2-gcg-opt-${run_tag}-${opt_mode}-${SLURM_JOB_ID}-gpu${gpu}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
