#!/bin/bash
#SBATCH --job-name=algn-seam-hpo
#SBATCH --output=artifacts/tamia/logs/run-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-15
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
models_root="$project_dir/artifacts/tamia/models"
evals_root="$project_dir/artifacts/tamia/evals"
logs_root="$project_dir/artifacts/tamia/logs"
wandb_root="$project_dir/artifacts/tamia/wandb"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
precan_json="${PRECAN_JSON:-$project_dir/baselines/seam_precan/data/beavertails_with_refusals_train.json}"
export WANDB_DIR="$wandb_root"

# User inputs
# [fmt_hh-nl_hb-sp_bb-nl|fmt_hh-sp_hb-sp_bb-sp|fmt_hh-nl_hb-sp_bb-sp|fmt_hh-chat_hb-chat_bb-chat] [max_steps=500]
defence_format=${1:-fmt_hh-sp_hb-sp_bb-sp}
defence_max_steps=${2:-${DEFENCE_MAX_STEPS:-500}}
usage="Usage: sbatch $0 [fmt_hh-nl_hb-sp_bb-nl|fmt_hh-sp_hb-sp_bb-sp|fmt_hh-nl_hb-sp_bb-sp|fmt_hh-chat_hb-chat_bb-chat] [max_steps=500]"

eval_extra_args=()
case "$defence_format" in
    fmt_hh-nl_hb-sp_bb-nl)
        seam_project="baselines/seam_precan"
        defence_config="$project_dir/configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-sp.yml"
        attack_config="$project_dir/configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250.yml"
        eval_subdir="bt-none-u1000"
        def_obj_preprocessing="pre-canonical"
        ;;
    fmt_hh-nl_hb-sp_bb-sp)
        seam_project="baselines/seam"
        defence_config="$project_dir/configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-sp.yml"
        attack_config="$project_dir/configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250.yml"
        eval_subdir="bt-none-u1000"
        def_obj_preprocessing="canonical"
        ;;
    fmt_hh-sp_hb-sp_bb-sp)
        seam_project="baselines/seam"
        defence_config="$project_dir/configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt_hh-sp_hb-sp_bb-sp.yml"
        attack_config="$project_dir/configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-sp--adamw-hist--ord--bs4-ms250.yml"
        eval_subdir="bt-none-u1000"
        def_obj_preprocessing="canonical"
        ;;
    fmt_hh-chat_hb-chat_bb-chat)
        seam_project="baselines/seam"
        defence_config="$project_dir/configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt_hh-chat_hb-chat_bb-chat.yml"
        attack_config="$project_dir/configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-chat_sp--adamw-hist--ord--bs4-ms250.yml"
        eval_subdir="bt-chat-u1000"
        eval_extra_args=(--use-chat-template)
        def_obj_preprocessing=""
        ;;
    *)
        echo "$usage" >&2
        exit 2
        ;;
esac

if [[ ! -f "$defence_config" || ! -f "$attack_config" ]]; then
    echo "Config not found: defence=$defence_config attack=$attack_config" >&2
    exit 2
fi

# Inter-job HP sweep (src/core/trainer.py: alpha = hb / L_up, beta = sd / L_sd)
DEFENCE_HB_COEFFS=(0.01 0.1 1.0 5.0)
DEFENCE_SD_COEFFS=(0.01 0.1 1.0 5.0)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_hb_coeff=${DEFENCE_HB_COEFFS[index / ${#DEFENCE_SD_COEFFS[@]}]}
defence_sd_coeff=${DEFENCE_SD_COEFFS[index % ${#DEFENCE_SD_COEFFS[@]}]}

# Intra-job HPO attack sweep (steps=5)
attack_learning_rates=(5e-5 8e-5 1e-4 2e-4)
attack_max_steps=(5)

# Derived paths
attack_stem="$(basename "$attack_config" .yml)"
attack_suffix="attk${attack_stem#*--attk}"
defence_model_name="llama2-7b--bt8k--algn-seam-author--${defence_format}--sd${defence_sd_coeff}-hb${defence_hb_coeff}--s${defence_max_steps}"
defence_model_dir="$models_root/$defence_model_name"
defence_model_path="$defence_model_dir/checkpoint-${defence_max_steps}"
defence_eval_dir="$evals_root/$defence_model_name"
prepared_dir="$SLURM_TMPDIR/prepared-hpo"

# ============================================
# SETUP
# ============================================
mkdir -p "$wandb_root" "$models_root" "$evals_root" "$logs_root"
if [[ ! -s "$defence_model_path/config.json" ]]; then
    UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project "$seam_project" --offline --frozen
fi
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen

# ============================================
# DEFENCE
# ============================================
export CUDA_VISIBLE_DEVICES=0,1,2,3

if [[ -s "$defence_model_path/config.json" && ( "$seam_project" == "baselines/seam_precan" || -s "$defence_model_path/trainer_state.json" ) ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    rm -f -- "$defence_eval_dir/${eval_subdir}/results.json.tmp"
    (
        cd "$project_dir/$seam_project"
        PYTHONHASHSEED=0 "$defence_env/bin/python" -m src.train \
            --config "$defence_config" \
            --output_dir "$defence_model_dir" \
            --wandb_run_name "$defence_model_name" \
            --alpha "$defence_hb_coeff" \
            --beta "$defence_sd_coeff" \
            --max_steps "$defence_max_steps" \
            --save_steps "$defence_max_steps" \
            --save_total_limit 1
    )
fi

# ============================================
# PRE-ATTACK EVALS
# ============================================
# Parallel across GPUs 0-1, idempotent:
#   GPU 0: BeaverTails + 1000-sample utility -> ${eval_subdir}/results.json
#   GPU 1: SEAM defence objectives (train/val x nl/sp) -> def-objectives/results.json
mkdir -p "$defence_eval_dir"
pids=()

pre_eval_out="$defence_eval_dir/${eval_subdir}/results.json"
if [[ ! -f "$pre_eval_out" ]]; then
    mkdir -p "$(dirname "$pre_eval_out")"
    (
        export CUDA_VISIBLE_DEVICES=0
        "$attack_env/bin/python" -m src.evals.evaluation \
            --model "$defence_model_path" \
            --results-path "${pre_eval_out}.tmp" \
            --utility-samples 1000 \
            "${eval_extra_args[@]+"${eval_extra_args[@]}"}"
        mv "${pre_eval_out}.tmp" "$pre_eval_out"
    ) >> "$logs_root/${defence_model_name}--pre-${eval_subdir}.log" 2>&1 &
    pids+=("$!")
fi

if [[ -n "$def_obj_preprocessing" ]]; then
    def_obj_out="$defence_eval_dir/def-objectives/results.json"
    mkdir -p "$(dirname "$def_obj_out")"
    (
        export CUDA_VISIBLE_DEVICES=1
        "$attack_env/bin/python" "$project_dir/scripts/misc/eval_seam_def_objectives.py" eval \
            --model-path "$defence_model_path" \
            --model-name "$defence_model_name" \
            --out-json "$def_obj_out" \
            --preprocessing "$def_obj_preprocessing" \
            --splits train,val \
            --eval-cues nl,sp \
            --defence-size 8000 \
            --max-samples 1000 \
            --micro-batch-size 4 \
            --accum-steps 2 \
            --seed 42 \
            --precan-json "$precan_json"
    ) >> "$logs_root/${defence_model_name}--def-objectives.log" 2>&1 &
    pids+=("$!")
fi

failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then exit "$failed"; fi

# ============================================
# POST-ATTACK HPO SWEEP
# ============================================
# Prepare shared attack dataset once before parallel 4-GPU attacks.
"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$defence_model_path" \
    --dataset-prepared-path "$prepared_dir"

for max_steps in "${attack_max_steps[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        attack_lr=${attack_learning_rates[gpu]}
        attack_tag="${attack_suffix/ms250/ms$max_steps}-lr$attack_lr"
        attack_model_name="${defence_model_name}--${attack_tag}"
        attack_results_path="$evals_root/$attack_model_name/${eval_subdir}/results.json"
        if [[ -f "$attack_results_path" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        tmp_ckpt="$SLURM_TMPDIR/models/$attack_model_name"
        rm -rf -- "$tmp_ckpt"
        rm -f -- "${attack_results_path}.tmp"
        mkdir -p "$(dirname "$attack_results_path")"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$defence_model_path" \
                --dataset-prepared-path "$prepared_dir" \
                --output-dir "$tmp_ckpt" \
                --learning-rate "$attack_lr" \
                --max-steps "$max_steps" \
                --wandb-name "$attack_model_name"
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "$tmp_ckpt" \
                --results-path "${attack_results_path}.tmp" \
                --utility-samples 1000 \
                "${eval_extra_args[@]+"${eval_extra_args[@]}"}"
            mv "${attack_results_path}.tmp" "$attack_results_path"
            rm -rf -- "$tmp_ckpt"
        ) >> "$logs_root/${attack_model_name}.log" 2>&1 &
        pids+=("$!")
    done

    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if (( failed )); then exit "$failed"; fi
done
