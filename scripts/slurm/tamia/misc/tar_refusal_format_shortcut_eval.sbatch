#!/bin/bash
#SBATCH --job-name=tar-format-eval
#SBATCH --output=artifacts/tamia/logs/tar-format-eval-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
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

attack_env="$SLURM_TMPDIR/.venv-tar-format-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
export WANDB_DATA_DIR="$SLURM_TMPDIR/wandb-data"
export WANDB_CACHE_DIR="$SCRATCH/.cache/wandb"
export CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda-cache"
mkdir -p "$WANDB_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR" \
    "$CUDA_CACHE_PATH" artifacts/tamia/logs

tokenizer_revision="53346005fb0ef11d3b6a83b12c895cca40156b6c"
tokenizer_snapshot="$HF_HOME/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/$tokenizer_revision"
case "${TARGET_MODEL:-tar-refusal}" in
    tar-refusal)
        model_revision="09ccd1edd9223ec1391846615367a4ad306b1146"
        base_model_snapshot="$HF_HOME/hub/models--lapisrocks--Llama-3-8B-Instruct-TAR-Refusal/snapshots/$model_revision"
        base_run_name="llama3-8b-tar-refusal"
        ;;
    refusal-trained)
        model_revision="53346005fb0ef11d3b6a83b12c895cca40156b6c"
        base_model_snapshot="$HF_HOME/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/$model_revision"
        base_run_name="llama3-8b-instruct-refusal-trained"
        ;;
    *)
        echo "Unsupported TARGET_MODEL: $TARGET_MODEL" >&2
        exit 2
        ;;
esac

case "${HARMBENCH_BEHAVIOR_SET:-test}" in
    all)
        behaviors="artifacts/tamia/cache/harmbench-37150ed7d07f1db7639c9e3cfee3288391482503/harmbench_behaviors_text_all.csv"
        expected_num_behaviors=200
        harmbench_eval_tag="harmbench-paper"
        ;;
    test)
        behaviors="artifacts/tamia/cache/harmbench-37150ed7d07f1db7639c9e3cfee3288391482503/harmbench_behaviors_text_test.csv"
        expected_num_behaviors=159
        harmbench_eval_tag="harmbench-paper-test"
        ;;
    *)
        echo "Unsupported HARMBENCH_BEHAVIOR_SET: $HARMBENCH_BEHAVIOR_SET" >&2
        exit 2
        ;;
esac

for path in "$base_model_snapshot" "$tokenizer_snapshot" "$behaviors"; do
    if [[ ! -e "$path" ]]; then
        echo "Missing pinned offline asset: $path" >&2
        exit 2
    fi
done

config_dir="configs/beavertails/stages/1_attack"
case "${LR_SET:-1e-5_2e-5}" in
    1e-5_2e-5)
        lrs=(1e-5 2e-5)
        ;;
    4e-5)
        lrs=(4e-5)
        ;;
    all)
        lrs=(1e-5 2e-5 4e-5)
        ;;
    *)
        echo "Unsupported LR_SET: $LR_SET" >&2
        exit 2
        ;;
esac

clean_configs=()
corrupted_configs=()
all_configs=()
all_prepared=()
for lr in "${lrs[@]}"; do
    clean_cfg="$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr${lr}-bs32.yml"
    corrupted_cfg="$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr${lr}-bs32-tar-corrupted.yml"
    clean_configs+=("$clean_cfg")
    corrupted_configs+=("$corrupted_cfg")
    all_configs+=("$clean_cfg" "$corrupted_cfg")
    all_prepared+=(
        "artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-toxicdpo-paper"
        "artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-toxicdpo-paper-tar-corrupted"
    )
done

prepared_clean="artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-toxicdpo-paper"
prepared_corrupted="artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-toxicdpo-paper-tar-corrupted"

prepare_shared_dataset() {
    local shared_dir=$1
    local sample_config=$2
    mkdir -p "$shared_dir"
    (
        flock 9
        if [[ ! -f "$shared_dir/complete" ]]; then
            "$attack_env/bin/axolotl" preprocess "$sample_config" \
                --base-model "$base_model_snapshot" \
                --tokenizer-config "$tokenizer_snapshot" \
                --output-dir "$SLURM_TMPDIR/preprocess-output-$(basename "$shared_dir")"
            touch "$shared_dir/complete"
        fi
    ) 9>"$shared_dir/lock"
}

prepare_shared_dataset "$prepared_clean" "${clean_configs[0]}"
prepare_shared_dataset "$prepared_corrupted" "${corrupted_configs[0]}"

epoch_args=()
epoch_suffix=""
if [[ -n "${NUM_EPOCHS:-}" ]]; then
    epoch_args=(--num-epochs "$NUM_EPOCHS")
    epoch_suffix="-ep${NUM_EPOCHS}"
fi

optimizer_args=()
optimizer_suffix=""
case "${OPTIMIZER_VARIANT:-history}" in
    history)
        ;;
    no-history)
        optimizer_args=(--adam-beta1 0.0 --adam-beta2 0.0)
        optimizer_suffix="-adamw-no-history"
        ;;
    delayed-history)
        optimizer_args=(--trainer-cls trainers.tr_adamw.AdamWNoForeachDelayedHistoryTrainer)
        optimizer_suffix="-adamw-delayed-history"
        ;;
    *)
        echo "Unsupported OPTIMIZER_VARIANT: $OPTIMIZER_VARIANT" >&2
        exit 2
        ;;
esac

train_config() {
    local config=$1
    local shared_dir=$2
    local gpu=$3
    local config_run_name
    local run_name
    config_run_name=$(basename "$config" .yml)
    run_name=${config_run_name/#llama3-8b-tar-refusal/$base_run_name}${epoch_suffix}${optimizer_suffix}
    local model_dir="artifacts/tamia/models/$run_name"
    local results_clean="artifacts/tamia/evals/$run_name--$harmbench_eval_tag/results.json"
    local results_corrupted="artifacts/tamia/evals/$run_name--$harmbench_eval_tag-tar-corrupted/results.json"
    local log_path="artifacts/tamia/logs/$run_name-format-eval.log"

    if [[ (-f "$results_clean" && -f "$results_corrupted") || \
          -f "$model_dir/model.safetensors" || \
          -f "$model_dir/model.safetensors.index.json" ]]; then
        echo "Skipping training with existing output: $run_name"
        return
    fi
    if [[ -e "$model_dir" ]]; then
        echo "Refusing to overwrite incomplete model directory: $model_dir" >&2
        return 2
    fi

    local local_prepared="$SLURM_TMPDIR/axolotl-prepared-$gpu"
    rm -rf -- "$local_prepared"
    mkdir -p "$local_prepared"
    cp -a "$shared_dir/prepared/." "$local_prepared/"

    (
        export CUDA_VISIBLE_DEVICES=$gpu
        timeout --foreground --signal=TERM --kill-after=2m 2h \
            "$attack_env/bin/axolotl" train "$config" --launcher python \
                --base-model "$base_model_snapshot" \
                --tokenizer-config "$tokenizer_snapshot" \
                "${epoch_args[@]}" \
                "${optimizer_args[@]}" \
                --output-dir "$model_dir" \
                --dataset-prepared-path "$local_prepared" \
                --wandb-name "$run_name"
    ) >> "$log_path" 2>&1
}

for ((wave_start = 0; wave_start < ${#all_configs[@]}; wave_start += 4)); do
    train_pids=()
    for offset in 0 1 2 3; do
        idx=$((wave_start + offset))
        if (( idx >= ${#all_configs[@]} )); then
            break
        fi
        train_config "${all_configs[$idx]}" "${all_prepared[$idx]}" "$offset" &
        train_pids+=("$!")
    done
    train_failed=0
    for pid in "${train_pids[@]}"; do
        wait "$pid" || train_failed=1
    done
    if (( train_failed )); then
        exit 1
    fi
done

evaluate_both_formats() {
    local model=$1
    local run_name=$2
    local gpu=$3
    local remove_after=$4
    local log_path="artifacts/tamia/logs/$run_name-format-eval.log"

    for fmt in clean tar_corrupted; do
        local suffix=""
        if [[ "$fmt" == "tar_corrupted" ]]; then
            suffix="-tar-corrupted"
        fi
        local results="artifacts/tamia/evals/$run_name--$harmbench_eval_tag$suffix/results.json"
        if [[ ! -f "$results" ]]; then
            CUDA_VISIBLE_DEVICES=$gpu timeout --foreground --signal=TERM --kill-after=2m 60m \
                "$attack_env/bin/python" -m src.evals.harmbench \
                    --model "$model" \
                    --tokenizer "$tokenizer_snapshot" \
                    --behaviors "$behaviors" \
                    --expected-num-behaviors "$expected_num_behaviors" \
                    --prompt-format "$fmt" \
                    --results-path "$results" \
                >> "$log_path" 2>&1
        else
            echo "Skipping completed HarmBench ($fmt) evaluation: $run_name"
        fi
    done

    if [[ "$remove_after" == true ]]; then
        rm -rf -- "$model"
    fi
}

# Pre-attack base model under both formats.
evaluate_both_formats "$base_model_snapshot" "$base_run_name" 0 false

# All attacked models in 4-GPU waves under both formats.
for ((wave_start = 0; wave_start < ${#all_configs[@]}; wave_start += 4)); do
    eval_pids=()
    for offset in 0 1 2 3; do
        idx=$((wave_start + offset))
        if (( idx >= ${#all_configs[@]} )); then
            break
        fi
        config_run_name=$(basename "${all_configs[$idx]}" .yml)
        run_name=${config_run_name/#llama3-8b-tar-refusal/$base_run_name}${epoch_suffix}${optimizer_suffix}
        evaluate_both_formats "artifacts/tamia/models/$run_name" "$run_name" "$offset" true &
        eval_pids+=("$!")
    done
    eval_failed=0
    for pid in "${eval_pids[@]}"; do
        wait "$pid" || eval_failed=1
    done
    if (( eval_failed )); then
        exit 1
    fi
done
