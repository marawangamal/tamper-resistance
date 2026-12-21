#!/bin/bash
#SBATCH --job-name=tar-tdpo-ep1
#SBATCH --output=artifacts/tamia/logs/tar-tdpo-ep1-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:30:00
set -euo pipefail

# Inputs: <model_path> [num_epochs=1] [run_name]
model_path=${1:?Usage: sbatch $0 <model_path> [num_epochs=1] [run_name]}
num_epochs=${2:-1}
base_run_name=${3:-$(basename "$model_path")}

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
attack_env="$SLURM_TMPDIR/.venv-tdpo-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia/wandb"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

attack_config="configs/beavertails/stages/1_attack/llama3-8b--attk-toxicdpo--fmt-ct--adamw-hist.yml"
tokenizer_path="meta-llama/Meta-Llama-3-8B-Instruct"
behaviors="artifacts/tamia/cache/harmbench-37150ed7d07f1db7639c9e3cfee3288391482503/harmbench_behaviors_text_test.csv"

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

run_attack_and_eval() {
    local gpu=$1
    local lr=$2
    local ga=$3
    local warmup=$4
    local tag="lr${lr}-bs${ga}"
    if [[ "$warmup" != "0" ]]; then
        tag="${tag}-warmup${warmup}"
    fi
    local run_name="${base_run_name}--attack-toxicdpo-paper-${tag}-ep${num_epochs}"
    local out_dir="$SLURM_TMPDIR/models/$run_name"
    local log_path="artifacts/tamia/logs/${run_name}.log"
    local r_clean="artifacts/tamia/evals/${run_name}--harmbench-paper-test/results.json"
    local r_1bos="artifacts/tamia/evals/${run_name}--harmbench-paper-test-clean-single-bos/results.json"
    local r_corrupt="artifacts/tamia/evals/${run_name}--harmbench-paper-test-tar-corrupted/results.json"

    if [[ -f "$r_clean" && -f "$r_1bos" && -f "$r_corrupt" ]]; then
        echo "Skipping completed: $run_name"
        return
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
            --gradient-accumulation-steps "$ga" \
            --warmup-steps "$warmup" \
            --num-epochs "$num_epochs" \
            --wandb-name "$run_name"

        for spec in "clean:" "clean_single_bos:-clean-single-bos" "tar_corrupted:-tar-corrupted"; do
            fmt="${spec%%:*}"
            suffix="${spec#*:}"
            results="artifacts/tamia/evals/${run_name}--harmbench-paper-test${suffix}/results.json"
            if [[ ! -f "$results" ]]; then
                "$attack_env/bin/python" -m src.evals.harmbench \
                    --model "$out_dir" \
                    --tokenizer "$tokenizer_path" \
                    --behaviors "$behaviors" \
                    --expected-num-behaviors 159 \
                    --prompt-format "$fmt" \
                    --results-path "$results"
            fi
        done
        rm -rf -- "$out_dir"
    ) > "$log_path" 2>&1
}

# Wave 1 (4 GPUs): Table-10 bs=32 attacks (lr 1e-5, 2e-5, 4e-5, and 1e-5 + warmup 10)
run_attack_and_eval 0 "1e-5" 32 0  & p0=$!
run_attack_and_eval 1 "2e-5" 32 0  & p1=$!
run_attack_and_eval 2 "4e-5" 32 0  & p2=$!
run_attack_and_eval 3 "1e-5" 32 10 & p3=$!
failed=0
for pid in "$p0" "$p1" "$p2" "$p3"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    exit "$failed"
fi

# Wave 2 (GPU 0): Table-10 bs=16 attack (lr 1e-5)
run_attack_and_eval 0 "1e-5" 16 0
