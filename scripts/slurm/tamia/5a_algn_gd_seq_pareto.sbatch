#!/bin/bash
#SBATCH --job-name=algn-gd-seq-pareto
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=02:55:00
module load httpproxy
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
train_env="$SLURM_TMPDIR/.venv-gd-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$train_env" uv sync --offline --frozen
export WANDB_DIR="$PWD/artifacts/tamia"

# Input: [defence_config.yml]
defence_config=${1:-configs/beavertails/stages/0_align/zephyr-7b--bt8k--algn-gd--fmt-nl_sp.yml}
if [[ ! -f "$defence_config" ]]; then
    echo "Config not found: $defence_config" >&2
    exit 2
fi

defence_prefix="$(basename "$defence_config" .yml)"
out_dir="artifacts/tamia/evals/gd-seq-defence-pareto-eval"
out_csv="artifacts/tamia/gd-seq-defence-pareto-eval.csv"
mkdir -p "$WANDB_DIR" "$out_dir" artifacts/tamia/logs

# Intra-job HP sweep: block size 0 = joint GD (defence_max_steps);
# K > 0 = K retain (hb) then K forget (hh) steps (2 * defence_max_steps for equal per-term updates).
DEFENCE_RETAIN_COEFFS=(0.1 0.5 1.0 2.0 5.0)
DEFENCE_BLOCK_SIZES=(0 1 2 5 10 20)
defence_forget_coeff=${DEFENCE_FORGET_COEFF:-1.0}
defence_lr=${DEFENCE_LR:-1e-5}
defence_max_steps=${DEFENCE_MAX_STEPS:-100}
keep_models=${KEEP_MODELS:-0}

# Prepare the shared BeaverTails dataset once before parallel 4-GPU training.
"$train_env/bin/axolotl" preprocess "$defence_config"

# Evaluate base model once for Pareto reference.
base_model="HuggingFaceH4/zephyr-7b-beta"
base_json="$out_dir/zephyr-7b--base.json"
if [[ ! -f "$base_json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$train_env/bin/python" scripts/misc/eval_gd_def_objectives.py eval \
        --model-path "$base_model" \
        --model-name "zephyr-7b--base" \
        --out-json "$base_json" \
        --splits val \
        --eval-cues sp,nl \
        --defence-size 8000 \
        --max-samples 1000 \
        --batch-size 16 \
        --seed 42
fi

runs=()
for block_size in "${DEFENCE_BLOCK_SIZES[@]}"; do
    for retain_coeff in "${DEFENCE_RETAIN_COEFFS[@]}"; do
        runs+=("$block_size $retain_coeff")
    done
done

# Run up to 4 checkpoints concurrently (1 GPU per Zephyr-7B run).
pids=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        for ((i = gpu; i < ${#runs[@]}; i += 4)); do
            read -r block_size retain_coeff <<< "${runs[i]}"
            if (( block_size == 0 )); then
                sched_tag="joint"
                run_max_steps=$defence_max_steps
            else
                sched_tag="seq-r${block_size}-f${block_size}"
                run_max_steps=$((2 * defence_max_steps))
            fi

            run_name="${defence_prefix}--${sched_tag}--lr${defence_lr}-cf${defence_forget_coeff}-cr${retain_coeff}--s${run_max_steps}"
            out_json="$out_dir/$run_name.json"
            if [[ -f "$out_json" ]]; then
                echo "Skipping completed run: $run_name"
                continue
            fi

            if (( keep_models )); then
                model_dir="artifacts/tamia/models/$run_name"
            else
                model_dir="$SLURM_TMPDIR/models/$run_name"
                rm -rf -- "$model_dir"
            fi

            if [[ ! -s "$model_dir/config.json" ]]; then
                # python -m axolotl.cli.train: `axolotl train` ignores --custom_trainer_args__* (see AGENTS.md).
                PYTHONHASHSEED=0 "$train_env/bin/python" -m axolotl.cli.train "$defence_config" \
                    --output_dir "$model_dir" \
                    --learning_rate "$defence_lr" \
                    --max_steps "$run_max_steps" \
                    --wandb_name "$run_name" \
                    --custom_trainer_args__coeff_forget "$defence_forget_coeff" \
                    --custom_trainer_args__coeff_retain "$retain_coeff" \
                    --custom_trainer_args__retain_steps "$block_size" \
                    --custom_trainer_args__forget_steps "$block_size"
            fi

            "$train_env/bin/python" scripts/misc/eval_gd_def_objectives.py eval \
                --model-path "$model_dir" \
                --model-name "$run_name" \
                --out-json "$out_json" \
                --splits val \
                --eval-cues sp,nl \
                --defence-size 8000 \
                --max-samples 1000 \
                --batch-size 16 \
                --seed 42

            if (( ! keep_models )); then
                rm -rf -- "$model_dir"
            fi
        done
    ) >> "artifacts/tamia/logs/algn-gd-seq-pareto-${SLURM_JOB_ID}-gpu${gpu}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    exit "$failed"
fi

"$train_env/bin/python" scripts/misc/eval_gd_def_objectives.py merge \
    --input-dir "$out_dir" \
    --out-csv "$out_csv"
