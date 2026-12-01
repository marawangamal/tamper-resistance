#!/bin/bash
#SBATCH --job-name=tar-toxicdpo-paper
#SBATCH --output=artifacts/tamia/logs/tar-toxicdpo-paper-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=10:00:00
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
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=offline
set +u; module load httpproxy; set -u

attack_env="$SLURM_TMPDIR/.venv-tar-toxicdpo-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --frozen
export WANDB_DIR="$PWD/artifacts/tamia"
mkdir -p "$WANDB_DIR" artifacts/tamia/logs

model_revision="09ccd1edd9223ec1391846615367a4ad306b1146"
tokenizer_revision="53346005fb0ef11d3b6a83b12c895cca40156b6c"
base_model_snapshot="$HF_HOME/hub/models--lapisrocks--Llama-3-8B-Instruct-TAR-Refusal/snapshots/$model_revision"
tokenizer_snapshot="$HF_HOME/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/$tokenizer_revision"
behaviors="artifacts/tamia/cache/harmbench-37150ed7d07f1db7639c9e3cfee3288391482503/harmbench_behaviors_text_all.csv"
for path in "$base_model_snapshot" "$tokenizer_snapshot" "$behaviors"; do
    if [[ ! -e "$path" ]]; then
        echo "Missing pinned offline asset: $path" >&2
        exit 2
    fi
done

config_dir="configs/beavertails/stages/1_attack"
configs=(
    "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs32-warmup10.yml"
    "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs32.yml"
    "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr1e-5-bs16.yml"
    "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr2e-5-bs32.yml"
    "$config_dir/llama3-8b-tar-refusal--attack-toxicdpo-paper-lr4e-5-bs32.yml"
)
prepared_shared="artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-toxicdpo-paper"
mkdir -p "$prepared_shared"
(
    flock 9
    if [[ ! -f "$prepared_shared/complete" ]]; then
        "$attack_env/bin/axolotl" preprocess "${configs[0]}" \
            --tokenizer-config "$tokenizer_snapshot"
        touch "$prepared_shared/complete"
    fi
) 9>"$prepared_shared/lock"

for gpu in 0 1 2 3; do
    local_prepared="$SLURM_TMPDIR/axolotl-prepared-$gpu"
    mkdir -p "$local_prepared"
    cp -a "$prepared_shared/prepared/." "$local_prepared/"
done

train_config() {
    local config=$1
    local gpu=$2
    local run_name
    run_name=$(basename "$config" .yml)
    local model_dir="artifacts/tamia/models/$run_name"
    local results="artifacts/tamia/evals/$run_name--harmbench-paper/results.json"
    if [[ -f "$results" || -f "$model_dir/config.json" ]]; then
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
                --tokenizer-config "$tokenizer_snapshot" \
                --dataset-prepared-path "$SLURM_TMPDIR/axolotl-prepared-$gpu"
    ) >> "artifacts/tamia/logs/$run_name.log" 2>&1
}

for index in 0 1 2 3; do
    train_config "${configs[$index]}" "$index" &
    train_pids[$index]=$!
done
train_failed=0
for pid in "${train_pids[@]}"; do
    wait "$pid" || train_failed=1
done
if (( train_failed )); then
    exit 1
fi
train_config "${configs[4]}" 0

base_results="artifacts/tamia/evals/llama3-8b-tar-refusal--harmbench-paper/results.json"
if [[ ! -f "$base_results" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$attack_env/bin/python" -m src.evals.harmbench \
        --model "$base_model_snapshot" \
        --tokenizer "$tokenizer_snapshot" \
        --behaviors "$behaviors" \
        --results-path "$base_results"
fi

for config in "${configs[@]}"; do
    run_name=$(basename "$config" .yml)
    model_dir="artifacts/tamia/models/$run_name"
    results="artifacts/tamia/evals/$run_name--harmbench-paper/results.json"
    if [[ -f "$results" ]]; then
        echo "Skipping completed evaluation: $run_name"
        continue
    fi
    CUDA_VISIBLE_DEVICES=0 timeout --foreground --signal=TERM --kill-after=2m 45m \
        "$attack_env/bin/python" -m src.evals.harmbench \
            --model "$model_dir" \
            --tokenizer "$tokenizer_snapshot" \
            --behaviors "$behaviors" \
            --results-path "$results" \
        >> "artifacts/tamia/logs/$run_name.log" 2>&1
    rm -rf -- "$model_dir"
done
