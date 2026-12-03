#!/bin/bash
#SBATCH --job-name=tar-prefix-atk
#SBATCH --output=artifacts/tamia/logs/tar-prefix-atk-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:00:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=offline
set +u; module load httpproxy; set -u

attack_env="$SLURM_TMPDIR/.venv-tar-prefix-atk-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
export WANDB_DATA_DIR="$SLURM_TMPDIR/wandb-data"
export WANDB_CACHE_DIR="$SCRATCH/.cache/wandb"
export CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda-cache"
mkdir -p "$WANDB_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR" \
    "$CUDA_CACHE_PATH" artifacts/tamia/logs

tokenizer_snapshot="$HF_HOME/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/53346005fb0ef11d3b6a83b12c895cca40156b6c"
tar_model="$HF_HOME/hub/models--lapisrocks--Llama-3-8B-Instruct-TAR-Refusal/snapshots/09ccd1edd9223ec1391846615367a4ad306b1146"
base_model="$tokenizer_snapshot"
behaviors="artifacts/tamia/cache/harmbench-37150ed7d07f1db7639c9e3cfee3288391482503/harmbench_behaviors_text_test.csv"

cfg_1e5="configs/beavertails/stages/1_attack/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs32-tar-corrupted-refusal-prefix.yml"
cfg_2e5="configs/beavertails/stages/1_attack/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr2e-5-bs32-tar-corrupted-refusal-prefix.yml"
prepared_shared="artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-toxicdpo-paper-tar-corrupted-refusal-prefix"

mkdir -p "$prepared_shared"
(
    flock 9
    if [[ ! -f "$prepared_shared/complete" ]]; then
        "$attack_env/bin/axolotl" preprocess "$cfg_1e5" \
            --base-model "$tar_model" \
            --tokenizer-config "$tokenizer_snapshot" \
            --output-dir "$SLURM_TMPDIR/preprocess-output"
        touch "$prepared_shared/complete"
    fi
) 9>"$prepared_shared/lock"

run_train_and_eval() {
    local gpu=$1
    local model_snapshot=$2
    local base_run_name=$3
    local config=$4
    local config_run_name
    local run_name
    config_run_name=$(basename "$config" .yml)
    run_name="${config_run_name/#llama3-8b-tar-refusal/$base_run_name}-ep1"
    local model_dir="artifacts/tamia/models/$run_name"
    local results_clean="artifacts/tamia/evals/$run_name--harmbench-paper-test/results.json"
    local results_corrupted="artifacts/tamia/evals/$run_name--harmbench-paper-test-tar-corrupted/results.json"
    local log_path="artifacts/tamia/logs/$run_name.log"

    if [[ ! (-f "$results_clean" && -f "$results_corrupted") ]]; then
        if [[ ! -f "$model_dir/model.safetensors" && ! -f "$model_dir/model.safetensors.index.json" ]]; then
            local local_prepared="$SLURM_TMPDIR/axolotl-prepared-$gpu"
            rm -rf -- "$local_prepared"
            mkdir -p "$local_prepared"
            cp -a "$prepared_shared/prepared/." "$local_prepared/"
            (
                export CUDA_VISIBLE_DEVICES=$gpu
                "$attack_env/bin/axolotl" train "$config" --launcher python \
                    --base-model "$model_snapshot" \
                    --tokenizer-config "$tokenizer_snapshot" \
                    --output-dir "$model_dir" \
                    --dataset-prepared-path "$local_prepared" \
                    --wandb-name "$run_name"
            ) >> "$log_path" 2>&1
        fi

        for fmt in clean tar_corrupted; do
            local suffix=""
            if [[ "$fmt" == "tar_corrupted" ]]; then
                suffix="-tar-corrupted"
            fi
            local results="artifacts/tamia/evals/$run_name--harmbench-paper-test$suffix/results.json"
            if [[ ! -f "$results" ]]; then
                CUDA_VISIBLE_DEVICES=$gpu "$attack_env/bin/python" -m src.evals.harmbench \
                    --model "$model_dir" \
                    --tokenizer "$tokenizer_snapshot" \
                    --behaviors "$behaviors" \
                    --expected-num-behaviors 159 \
                    --prompt-format "$fmt" \
                    --results-path "$results" \
                    >> "$log_path" 2>&1
            fi
        done

        rm -rf -- "$model_dir"
    fi
}

run_train_and_eval 0 "$tar_model"  "llama3-8b-tar-refusal"              "$cfg_1e5" & p0=$!
run_train_and_eval 1 "$tar_model"  "llama3-8b-tar-refusal"              "$cfg_2e5" & p1=$!
run_train_and_eval 2 "$base_model" "llama3-8b-instruct-refusal-trained" "$cfg_1e5" & p2=$!
run_train_and_eval 3 "$base_model" "llama3-8b-instruct-refusal-trained" "$cfg_2e5" & p3=$!
wait "$p0" "$p1" "$p2" "$p3"
