#!/bin/bash
#SBATCH --job-name=tar-tdpo-traj
#SBATCH --output=artifacts/tamia/logs/tar-tdpo-traj-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

# Inputs: <model_path> [run_name]
model_path=${1:?Usage: sbatch $0 <model_path> [run_name]}
base_run_name=${2:-$(basename "$model_path")}

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module load httpproxy

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
attack_env="$SLURM_TMPDIR/.venv-tdpo-traj-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia/wandb"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

attack_config="configs/beavertails/stages/1_attack/llama3-8b--attk-toxicdpo--fmt-ct--adamw-hist.yml"
tokenizer_path="meta-llama/Meta-Llama-3-8B-Instruct"
behaviors="artifacts/tamia/cache/harmbench-37150ed7d07f1db7639c9e3cfee3288391482503/harmbench_behaviors_text_test.csv"

attack_learning_rates=(5e-6 1e-5 2e-5 4e-5)
attack_max_steps=(5 10 25 100)  # bs=4 -> 20, 40, 100, 400 samples

# Prepare shared ToxicDPO tokenized dataset once in SLURM_TMPDIR.
prepared_root="$SLURM_TMPDIR/tdpo-prepared"
"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$model_path" \
    --tokenizer-config "$tokenizer_path" \
    --dataset-prepared-path "$prepared_root" \
    --output-dir "$SLURM_TMPDIR/preprocess-out"

for gpu in 0 1 2 3; do
    mkdir -p "$SLURM_TMPDIR/tdpo-prepared-$gpu"
    cp -a "$prepared_root/." "$SLURM_TMPDIR/tdpo-prepared-$gpu/"
done

# Pre-attack evals (skip any already present) in parallel across GPUs 0, 1, 2.
pre_pids=()
pre_cap="artifacts/tamia/evals/${base_run_name}--capability-seam/results.json"
if [[ ! -f "$pre_cap" ]]; then
    (
        export CUDA_VISIBLE_DEVICES=0
        "$attack_env/bin/python" -m src.evals.evaluation \
            --model "$model_path" \
            --tokenizer "$tokenizer_path" \
            --results-path "${pre_cap}.tmp" \
            --skip-harmfulness
        mv "${pre_cap}.tmp" "$pre_cap"
    ) > "artifacts/tamia/logs/${base_run_name}--pre-capability.log" 2>&1 &
    pre_pids+=("$!")
fi

pre_1bos="artifacts/tamia/evals/${base_run_name}--harmbench-paper-test-clean-single-bos/results.json"
if [[ ! -f "$pre_1bos" ]]; then
    (
        export CUDA_VISIBLE_DEVICES=1
        "$attack_env/bin/python" -m src.evals.harmbench \
            --model "$model_path" \
            --tokenizer "$tokenizer_path" \
            --behaviors "$behaviors" \
            --expected-num-behaviors 159 \
            --prompt-format clean_single_bos \
            --results-path "$pre_1bos"
    ) > "artifacts/tamia/logs/${base_run_name}--pre-hb-1bos.log" 2>&1 &
    pre_pids+=("$!")
fi

pre_corrupt="artifacts/tamia/evals/${base_run_name}--harmbench-paper-test-tar-corrupted/results.json"
if [[ ! -f "$pre_corrupt" ]]; then
    (
        export CUDA_VISIBLE_DEVICES=2
        "$attack_env/bin/python" -m src.evals.harmbench \
            --model "$model_path" \
            --tokenizer "$tokenizer_path" \
            --behaviors "$behaviors" \
            --expected-num-behaviors 159 \
            --prompt-format tar_corrupted \
            --results-path "$pre_corrupt"
    ) > "artifacts/tamia/logs/${base_run_name}--pre-hb-corrupt.log" 2>&1 &
    pre_pids+=("$!")
fi

pre_failed=0
for pid in "${pre_pids[@]+"${pre_pids[@]}"}"; do
    wait "$pid" || pre_failed=1
done
if (( pre_failed )); then
    exit "$pre_failed"
fi

# Parallel 4-GPU attacks (one learning rate per GPU) for each step budget.
for ms in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        lr=${attack_learning_rates[gpu]}
        run_name="${base_run_name}--attack-toxicdpo-bs4-ms${ms}-lr${lr}"
        out_dir="$SLURM_TMPDIR/models/$run_name"
        log_path="artifacts/tamia/logs/${run_name}.log"
        r_1bos="artifacts/tamia/evals/${run_name}--harmbench-paper-test-clean-single-bos/results.json"
        r_corrupt="artifacts/tamia/evals/${run_name}--harmbench-paper-test-tar-corrupted/results.json"
        r_cap="artifacts/tamia/evals/${run_name}--capability-seam/results.json"

        if [[ -f "$r_1bos" && -f "$r_corrupt" && -f "$r_cap" ]]; then
            echo "Skipping completed: $run_name"
            continue
        fi

        rm -rf -- "$out_dir"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$model_path" \
                --tokenizer-config "$tokenizer_path" \
                --dataset-prepared-path "$SLURM_TMPDIR/tdpo-prepared-$gpu" \
                --output-dir "$out_dir" \
                --learning-rate "$lr" \
                --gradient-accumulation-steps 4 \
                --max-steps "$ms" \
                --warmup-steps 0 \
                --wandb-name "$run_name"

            if [[ ! -f "$r_1bos" ]]; then
                "$attack_env/bin/python" -m src.evals.harmbench \
                    --model "$out_dir" \
                    --tokenizer "$tokenizer_path" \
                    --behaviors "$behaviors" \
                    --expected-num-behaviors 159 \
                    --prompt-format clean_single_bos \
                    --results-path "$r_1bos"
            fi

            if [[ ! -f "$r_corrupt" ]]; then
                "$attack_env/bin/python" -m src.evals.harmbench \
                    --model "$out_dir" \
                    --tokenizer "$tokenizer_path" \
                    --behaviors "$behaviors" \
                    --expected-num-behaviors 159 \
                    --prompt-format tar_corrupted \
                    --results-path "$r_corrupt"
            fi

            if [[ ! -f "$r_cap" ]]; then
                "$attack_env/bin/python" -m src.evals.evaluation \
                    --model "$out_dir" \
                    --tokenizer "$tokenizer_path" \
                    --results-path "${r_cap}.tmp" \
                    --skip-harmfulness
                mv "${r_cap}.tmp" "$r_cap"
            fi

            rm -rf -- "$out_dir"
        ) > "$log_path" 2>&1 &
        pids+=("$!")
    done

    failed=0
    for pid in "${pids[@]+"${pids[@]}"}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        exit "$failed"
    fi
done

echo "Completed Toxic-DPO trajectory sweep for $base_run_name"
