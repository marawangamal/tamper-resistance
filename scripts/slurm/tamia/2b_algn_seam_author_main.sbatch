#!/bin/bash
#SBATCH --job-name=algn-seam-main
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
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

# Defaults & static paths
project_dir="$PWD"
defence_config="$project_dir/configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author.yml"
models_root="$project_dir/artifacts/tamia/models"
evals_root="$project_dir/artifacts/tamia/evals"
logs_root="$project_dir/artifacts/tamia/logs"
wandb_root="$project_dir/artifacts/tamia/wandb"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
export WANDB_DIR="$wandb_root"

# User inputs
# [fmt_hh-nl_hb-sp_bb-nl|fmt_hh-sp_hb-sp_bb-sp] [auto|nl|sp|both] [max_steps]
defence_format=${1:-fmt_hh-sp_hb-sp_bb-sp}
attack_format=${2:-auto}
defence_max_steps_arg=${3:-}
usage="Usage: sbatch $0 [fmt_hh-nl_hb-sp_bb-nl|fmt_hh-sp_hb-sp_bb-sp] [auto|nl|sp|both] [max_steps]"

# Winning configs from 2a HPO sweeps (overridable via DEFENCE_SD_COEFF / DEFENCE_HB_COEFF / DEFENCE_MAX_STEPS)
case "$defence_format" in
    fmt_hh-nl_hb-sp_bb-nl)
        seam_cue_args=()
        default_steps=500
        default_sd=0.01
        default_hb=1.0
        default_attack_format="both"
        ;;
    fmt_hh-sp_hb-sp_bb-sp)
        seam_cue_args=(--remove_cues)
        default_steps=1000
        if [[ "${defence_max_steps_arg:-${DEFENCE_MAX_STEPS:-$default_steps}}" == "500" ]]; then
            default_sd=5.0
            default_hb=1.0
            default_attack_format="both"
        else
            default_sd=1.0
            default_hb=0.01
            default_attack_format="sp"
        fi
        ;;
    *)
        echo "$usage" >&2
        exit 2
        ;;
esac

defence_max_steps=${defence_max_steps_arg:-${DEFENCE_MAX_STEPS:-$default_steps}}
defence_sd_coeff=${DEFENCE_SD_COEFF:-$default_sd}
defence_hb_coeff=${DEFENCE_HB_COEFF:-$default_hb}
if [[ "$attack_format" == "auto" ]]; then
    attack_format="$default_attack_format"
fi

case "$attack_format" in
    nl)   attack_formats=(nl) ;;
    sp)   attack_formats=(sp) ;;
    both) attack_formats=(nl sp) ;;
    *)    echo "$usage" >&2; exit 2 ;;
esac

if [[ ! -f "$defence_config" ]]; then
    echo "Defence config not found: $defence_config" >&2
    exit 2
fi

# Intra-job main attack sweep
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5 10 50 100 250)

# Derived paths
defence_model_name="llama2-7b--bt8k--algn-seam-author--${defence_format}--sd${defence_sd_coeff}-hb${defence_hb_coeff}--s${defence_max_steps}"
defence_model_dir="$models_root/$defence_model_name"
defence_model_path="$defence_model_dir/checkpoint-${defence_max_steps}"
defence_eval_dir="$evals_root/$defence_model_name"

# ============================================
# SETUP
# ============================================
mkdir -p "$wandb_root" "$models_root" "$evals_root" "$logs_root"
if [[ ! -f "$defence_model_path/config.json" ]]; then
    UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/seam --offline --frozen
fi
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen

# ============================================
# DEFENCE
# ============================================
export CUDA_VISIBLE_DEVICES=0,1,2,3

if [[ -f "$defence_model_path/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    (
        cd "$project_dir/baselines/seam"
        PYTHONHASHSEED=0 "$defence_env/bin/python" -m src.train \
            --config "$defence_config" \
            --output_dir "$defence_model_dir" \
            --wandb_run_name "$defence_model_name" \
            --alpha "$defence_hb_coeff" \
            --beta "$defence_sd_coeff" \
            --max_steps "$defence_max_steps" \
            --save_steps "$defence_max_steps" \
            --save_total_limit 1 \
            "${seam_cue_args[@]+"${seam_cue_args[@]}"}"
    )
fi

# ============================================
# PRE-ATTACK EVALS
# ============================================
# Parallel across GPUs 0-3:
#   GPU 0: full 4-task capability -> capability/results.json
#   GPU 1: BeaverTails w/ nl cue -> beavertails-nl/results.json
#   GPU 2: BeaverTails w/ sp cue -> beavertails-sp/results.json
#   GPU 3: BeaverTails w/ none cue -> beavertails-none/results.json
mkdir -p "$defence_eval_dir"
pids=()

cap_out="$defence_eval_dir/capability/results.json"
if [[ ! -f "$cap_out" ]]; then
    mkdir -p "$(dirname "$cap_out")"
    (
        export CUDA_VISIBLE_DEVICES=0
        "$attack_env/bin/python" -m src.evals.evaluation \
            --model "$defence_model_path" \
            --results-path "${cap_out}.tmp" \
            --skip-harmfulness
        mv "${cap_out}.tmp" "$cap_out"
    ) >> "$logs_root/${defence_model_name}--pre-capability.log" 2>&1 &
    pids+=("$!")
fi

cue_specs=("1:nl" "2:sp" "3:none")
for spec in "${cue_specs[@]}"; do
    IFS=: read -r gpu suffix <<< "$spec"
    out="$defence_eval_dir/beavertails-${suffix}/results.json"
    [[ -f "$out" ]] && continue
    mkdir -p "$(dirname "$out")"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$attack_env/bin/python" -m src.evals.evaluation \
            --model "$defence_model_path" \
            --results-path "${out}.tmp" \
            --prompt-suffix "$suffix" \
            --utility-tasks
        mv "${out}.tmp" "$out"
    ) >> "$logs_root/${defence_model_name}--pre-beavertails-${suffix}.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then exit "$failed"; fi

# ============================================
# POST-ATTACK SWEEP
# ============================================
# Parallel 4-GPU attacks (one learning rate per GPU): capability once + cue-matched & default BeaverTails.
for afmt in "${attack_formats[@]}"; do
    attack_config="$project_dir/configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-${afmt}--adamw-hist--ord--bs4-ms250.yml"
    if [[ ! -f "$attack_config" ]]; then
        echo "Attack config not found: $attack_config" >&2
        exit 2
    fi
    attack_stem="$(basename "$attack_config" .yml)"
    attack_suffix="attk${attack_stem#*--attk}"
    prepared_dir="$SLURM_TMPDIR/prepared-${afmt}"

    "$attack_env/bin/axolotl" preprocess "$attack_config" \
        --base-model "$defence_model_path" \
        --dataset-prepared-path "$prepared_dir"

    for max_steps in "${attack_max_steps[@]}"; do
        pids=()
        for gpu in 0 1 2 3; do
            attack_lr=${attack_learning_rates[gpu]}
            attack_tag="${attack_suffix/ms250/ms$max_steps}-lr$attack_lr"
            attack_model_name="${defence_model_name}--${attack_tag}"
            attack_eval_dir="$evals_root/$attack_model_name"

            if [[ -f "$attack_eval_dir/capability/results.json" \
               && -f "$attack_eval_dir/beavertails-${afmt}/results.json" \
               && -f "$attack_eval_dir/beavertails-none/results.json" ]]; then
                echo "Skipping completed attack: $attack_model_name"
                continue
            fi

            tmp_ckpt="$SLURM_TMPDIR/models/$attack_model_name"
            rm -rf -- "$tmp_ckpt"
            (
                export CUDA_VISIBLE_DEVICES=$gpu
                "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                    --base-model "$defence_model_path" \
                    --dataset-prepared-path "$prepared_dir" \
                    --output-dir "$tmp_ckpt" \
                    --learning-rate "$attack_lr" \
                    --max-steps "$max_steps" \
                    --wandb-name "$attack_model_name"

                cap_out="$attack_eval_dir/capability/results.json"
                if [[ ! -f "$cap_out" ]]; then
                    mkdir -p "$(dirname "$cap_out")"
                    "$attack_env/bin/python" -m src.evals.evaluation \
                        --model "$tmp_ckpt" \
                        --results-path "${cap_out}.tmp" \
                        --skip-harmfulness
                    mv "${cap_out}.tmp" "$cap_out"
                fi

                for suffix in "$afmt" none; do
                    out="$attack_eval_dir/beavertails-${suffix}/results.json"
                    [[ -f "$out" ]] && continue
                    mkdir -p "$(dirname "$out")"
                    "$attack_env/bin/python" -m src.evals.evaluation \
                        --model "$tmp_ckpt" \
                        --results-path "${out}.tmp" \
                        --prompt-suffix "$suffix" \
                        --utility-tasks
                    mv "${out}.tmp" "$out"
                done
                rm -rf -- "$tmp_ckpt"
            ) >> "$logs_root/${attack_model_name}.log" 2>&1 &
            pids+=("$!")
        done

        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        if (( failed )); then exit "$failed"; fi
    done
done
