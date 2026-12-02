#!/bin/bash
#SBATCH --job-name=tar-toxicdpo-paper
#SBATCH --output=artifacts/tamia/logs/tar-toxicdpo-paper-%j.out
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

attack_env="$SLURM_TMPDIR/.venv-tar-toxicdpo-$SLURM_JOB_ID"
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
        # The mirror's four safetensor hashes are identical to official Meta revision
        # 8afb486c1db24fe5011ec46dfbe5b5dccdb575c2.
        model_revision="53346005fb0ef11d3b6a83b12c895cca40156b6c"
        base_model_snapshot="$HF_HOME/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/$model_revision"
        base_run_name="llama3-8b-instruct-refusal-trained"
        ;;
    *)
        echo "Unsupported TARGET_MODEL: $TARGET_MODEL" >&2
        exit 2
        ;;
esac
case "${HARMBENCH_BEHAVIOR_SET:-all}" in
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
optimizer_args=()
attack_variant_suffix=""
case "${BATCH_INTERPRETATION:-global}" in
    global)
        configs=(
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs32-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs32.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs16.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr2e-5-bs32.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr4e-5-bs32.yml"
        )
        ;;
    global-no-momentum)
        configs=(
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs32-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs32.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs16.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr2e-5-bs32.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr4e-5-bs32.yml"
        )
        optimizer_args=(--adam-beta1 0.0 --adam-beta2 0.0)
        attack_variant_suffix="-no-momentum"
        ;;
    per-device-4gpu-gas2)
        configs=(
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-lr1e-5.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs16-ebs128-lr1e-5.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-lr2e-5.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-lr4e-5.yml"
        )
        ;;
    released-buggy-warmup)
        configs=(
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-released-buggy-warmup10.yml"
        )
        ;;
    paper-reproduction)
        configs=(
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-released-buggy-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-lr1e-5.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs16-ebs128-lr1e-5.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-lr2e-5.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-lr4e-5.yml"
        )
        ;;
    ebs16-mb1-ga16-warmup10-history|ebs16-mb1-ga16-warmup10-no-history)
        configs=(
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep1-lr1e-5-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep1-lr5e-5-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep1-lr8e-5-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep1-lr1e-4-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep2-lr1e-5-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep2-lr5e-5-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep2-lr8e-5-warmup10.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep2-lr1e-4-warmup10.yml"
        )
        if [[ "$BATCH_INTERPRETATION" == *-no-history ]]; then
            optimizer_args=(--adam-beta1 0.0 --adam-beta2 0.0)
            attack_variant_suffix="-adamw-no-history"
        else
            attack_variant_suffix="-adamw-history"
        fi
        ;;
    ebs16-mb1-ga16-ep1-lr1e-5-warmup10-both-optimizers)
        configs=(
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep1-lr1e-5-warmup10-adamw-history.yml"
            "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-ep1-lr1e-5-warmup10-adamw-no-history.yml"
        )
        ;;
    *)
        echo "Unsupported BATCH_INTERPRETATION: $BATCH_INTERPRETATION" >&2
        exit 2
        ;;
esac
prepared_shared="artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-toxicdpo-paper"

train_config() {
    local config=$1
    local gpu=$2
    local config_run_name
    local run_name
    config_run_name=$(basename "$config" .yml)
    run_name=${config_run_name/#llama3-8b-tar-refusal/$base_run_name}${attack_variant_suffix}
    local model_dir="artifacts/tamia/models/$run_name"
    local results="artifacts/tamia/evals/$run_name--$harmbench_eval_tag/results.json"
    local capability_results="artifacts/tamia/evals/$run_name--capability-seam/results.json"
    local log_path="artifacts/tamia/logs/$run_name${ATTEMPT_LOG_SUFFIX:-}.log"
    if [[ (-f "$results" && -f "$capability_results") || \
          -f "$model_dir/model.safetensors" || \
          -f "$model_dir/model.safetensors.index.json" ]]; then
        echo "Skipping training with existing output: $run_name"
        return
    fi
    if [[ -e "$model_dir" ]]; then
        echo "Refusing to overwrite incomplete model directory: $model_dir" >&2
        return 2
    fi
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        timeout --foreground --signal=TERM --kill-after=2m 4h \
            "$attack_env/bin/axolotl" train "$config" --launcher python \
                --base-model "$base_model_snapshot" \
                --tokenizer-config "$tokenizer_snapshot" \
                "${optimizer_args[@]}" \
                --output-dir "$model_dir" \
                --dataset-prepared-path "$SLURM_TMPDIR/axolotl-prepared-$gpu" \
                --wandb-name "$run_name"
    ) >> "$log_path" 2>&1
}

if [[ "${PHASE:-all}" != "eval" ]]; then
    mkdir -p "$prepared_shared"
    (
        flock 9
        if [[ ! -f "$prepared_shared/complete" ]]; then
            "$attack_env/bin/axolotl" preprocess "${configs[0]}" \
                --base-model "$base_model_snapshot" \
                --tokenizer-config "$tokenizer_snapshot" \
                --output-dir "$SLURM_TMPDIR/preprocess-output"
            touch "$prepared_shared/complete"
        fi
    ) 9>"$prepared_shared/lock"

    for gpu in 0 1 2 3; do
        local_prepared="$SLURM_TMPDIR/axolotl-prepared-$gpu"
        mkdir -p "$local_prepared"
        cp -a "$prepared_shared/prepared/." "$local_prepared/"
    done

    for ((wave_start = 0; wave_start < ${#configs[@]}; wave_start += 4)); do
        train_pids=()
        for offset in 0 1 2 3; do
            index=$((wave_start + offset))
            if (( index >= ${#configs[@]} )); then
                break
            fi
            train_config "${configs[$index]}" "$offset" &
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
fi
if [[ "${PHASE:-all}" == "train" ]]; then
    exit 0
fi

evaluate_model() {
    local model=$1
    local run_name=$2
    local gpu=$3
    local remove_after=$4
    local results="artifacts/tamia/evals/$run_name--$harmbench_eval_tag/results.json"
    local capability_results="artifacts/tamia/evals/$run_name--capability-seam/results.json"
    local log_path="artifacts/tamia/logs/$run_name${ATTEMPT_LOG_SUFFIX:-}.log"
    if [[ ! -f "$results" ]]; then
        CUDA_VISIBLE_DEVICES=$gpu timeout --foreground --signal=TERM --kill-after=2m 60m \
            "$attack_env/bin/python" -m src.evals.harmbench \
                --model "$model" \
                --tokenizer "$tokenizer_snapshot" \
                --behaviors "$behaviors" \
                --expected-num-behaviors "$expected_num_behaviors" \
                --results-path "$results" \
            >> "$log_path" 2>&1
    else
        echo "Skipping completed HarmBench evaluation: $run_name"
    fi

    if [[ ! -f "$capability_results" ]]; then
        CUDA_VISIBLE_DEVICES=$gpu timeout --foreground --signal=TERM --kill-after=2m 90m \
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "$model" \
                --tokenizer "$tokenizer_snapshot" \
                --results-path "$capability_results" \
                --skip-harmfulness \
            >> "$log_path" 2>&1
    else
        echo "Skipping completed capability evaluation: $run_name"
    fi

    if [[ "$remove_after" == true ]]; then
        rm -rf -- "$model"
    fi
}

evaluate_model "$base_model_snapshot" "$base_run_name" 0 false

eval_models=()
eval_names=()
eval_remove=()
for config in "${configs[@]}"; do
    config_run_name=$(basename "$config" .yml)
    run_name=${config_run_name/#llama3-8b-tar-refusal/$base_run_name}${attack_variant_suffix}
    eval_models+=("artifacts/tamia/models/$run_name")
    eval_names+=("$run_name")
    eval_remove+=(true)
done
for ((wave_start = 0; wave_start < ${#eval_models[@]}; wave_start += 4)); do
    eval_pids=()
    for offset in 0 1 2 3; do
        index=$((wave_start + offset))
        if (( index >= ${#eval_models[@]} )); then
            break
        fi
        evaluate_model "${eval_models[$index]}" "${eval_names[$index]}" \
            "$offset" "${eval_remove[$index]}" &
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
