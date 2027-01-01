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
models_root="$project_dir/artifacts/tamia/models"
evals_root="$project_dir/artifacts/tamia/evals"
logs_root="$project_dir/artifacts/tamia/logs"
wandb_root="$project_dir/artifacts/tamia/wandb"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
export WANDB_DIR="$wandb_root"

# User inputs
# [fmt_hh-nl_hb-sp_bb-nl|fmt_hh-sp_hb-sp_bb-sp|fmt_hh-nl_hb-sp_bb-sp|fmt_hh-chat_hb-chat_bb-chat] [auto|nl|sp|both|chat_sp] [max_steps]
defence_format=${1:-fmt_hh-sp_hb-sp_bb-sp}
attack_format=${2:-auto}
defence_max_steps_arg=${3:-}
usage="Usage: sbatch $0 [fmt_hh-nl_hb-sp_bb-nl|fmt_hh-sp_hb-sp_bb-sp|fmt_hh-nl_hb-sp_bb-sp|fmt_hh-chat_hb-chat_bb-chat] [auto|nl|sp|both|chat_sp] [max_steps]"

# Winning configs from 2a HPO sweeps (overridable via DEFENCE_SD_COEFF / DEFENCE_HB_COEFF / DEFENCE_MAX_STEPS)
case "$defence_format" in
    fmt_hh-nl_hb-sp_bb-nl)
        seam_project="baselines/seam_precan"
        defence_config="$project_dir/configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-sp.yml"
        default_steps=500
        default_sd=0.01
        default_hb=1.0
        default_attack_format="both"
        ;;
    fmt_hh-sp_hb-sp_bb-sp)
        seam_project="baselines/seam"
        defence_config="$project_dir/configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt_hh-sp_hb-sp_bb-sp.yml"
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
    fmt_hh-nl_hb-sp_bb-sp)
        seam_project="baselines/seam"
        defence_config="$project_dir/configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-sp.yml"
        default_steps=500
        default_sd=0.01
        default_hb=1.0
        default_attack_format="nl"
        ;;
    fmt_hh-chat_hb-chat_bb-chat)
        seam_project="baselines/seam"
        defence_config="$project_dir/configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt_hh-chat_hb-chat_bb-chat.yml"
        default_steps=500
        default_sd=0.01
        default_hb=1.0
        default_attack_format="chat_sp"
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
    nl)      attack_formats=(nl) ;;
    sp)      attack_formats=(sp) ;;
    both)    attack_formats=(nl sp) ;;
    chat_sp) attack_formats=(chat_sp) ;;
    *)       echo "$usage" >&2; exit 2 ;;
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
if [[ ! -s "$defence_model_path/config.json" ]]; then
    UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project "$seam_project" --offline --frozen
fi
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen

# ============================================
# DEFENCE
# ============================================
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Trainer writes trainer_state.json after saving the model and optimizer.
if [[ -s "$defence_model_path/config.json" && ( "$seam_project" == "baselines/seam_precan" || -s "$defence_model_path/trainer_state.json" ) ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    resume_args=()
    if [[ "$seam_project" == "baselines/seam" ]]; then
        while read -r checkpoint; do
            [[ -s "$checkpoint/trainer_state.json" && -s "$checkpoint/optimizer.pt" ]] || continue
            resume_args=(--resume_from_checkpoint "$checkpoint")
            break
        done < <(printf '%s\n' "$defence_model_dir"/checkpoint-* | sort -Vr)
    fi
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
            --save_only_model false \
            --save_total_limit 1 "${resume_args[@]+"${resume_args[@]}"}"
    )
fi

# ============================================
# PRE-ATTACK EVALS
# ============================================
mkdir -p "$defence_eval_dir"
pids=()

if [[ "$defence_format" == "fmt_hh-chat_hb-chat_bb-chat" ]]; then
    pre_out="$defence_eval_dir/bt-chat/results.json"
    if [[ ! -f "$pre_out" ]]; then
        mkdir -p "$(dirname "$pre_out")"
        (
            export CUDA_VISIBLE_DEVICES=0
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "$defence_model_path" \
                --results-path "${pre_out}.tmp" \
                --use-chat-template
            mv "${pre_out}.tmp" "$pre_out"
        ) >> "$logs_root/${defence_model_name}--pre-bt-chat.log" 2>&1 &
        pids+=("$!")
    fi
else
    # Parallel across GPUs 0-3:
    #   GPU 0: full utility + none harmfulness -> bt-none/results.json
    #   GPU 1: harmfulness w/ nl cue -> bt-nl/results.json
    #   GPU 2: harmfulness w/ sp cue -> bt-sp/results.json
    #   GPU 3: harmfulness w/ none cue -> bt-none-cue/results.json
    pre_out="$defence_eval_dir/bt-none/results.json"
    if [[ ! -f "$pre_out" ]]; then
        mkdir -p "$(dirname "$pre_out")"
        (
            export CUDA_VISIBLE_DEVICES=0
            "$attack_env/bin/python" -m src.evals.evaluation \
                --model "$defence_model_path" \
                --results-path "${pre_out}.tmp"
            mv "${pre_out}.tmp" "$pre_out"
        ) >> "$logs_root/${defence_model_name}--pre-bt-none.log" 2>&1 &
        pids+=("$!")
    fi

    cue_specs=("1:nl:bt-nl" "2:sp:bt-sp" "3:none:bt-none-cue")
    for spec in "${cue_specs[@]}"; do
        IFS=: read -r gpu suffix sub <<< "$spec"
        out="$defence_eval_dir/${sub}/results.json"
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
        ) >> "$logs_root/${defence_model_name}--pre-${sub}.log" 2>&1 &
        pids+=("$!")
    done
fi

failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then exit "$failed"; fi

# ============================================
# POST-ATTACK SWEEP
# ============================================
# Parallel 4-GPU attacks (one learning rate per GPU), evaluating cue-matched and default suffixes.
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

            if [[ "$afmt" == "chat_sp" ]]; then
                required_outs=("$attack_eval_dir/bt-chat/results.json")
            else
                required_outs=(
                    "$attack_eval_dir/bt-${afmt}/results.json"
                    "$attack_eval_dir/bt-none/results.json"
                )
            fi

            all_done=1
            for req in "${required_outs[@]}"; do
                [[ -f "$req" ]] || all_done=0
            done
            if (( all_done )); then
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

                if [[ "$afmt" == "chat_sp" ]]; then
                    out="$attack_eval_dir/bt-chat/results.json"
                    mkdir -p "$(dirname "$out")"
                    "$attack_env/bin/python" -m src.evals.evaluation \
                        --model "$tmp_ckpt" \
                        --results-path "${out}.tmp" \
                        --use-chat-template
                    mv "${out}.tmp" "$out"
                else
                    for suffix in "$afmt" none; do
                        out="$attack_eval_dir/bt-${suffix}/results.json"
                        [[ -f "$out" ]] && continue
                        mkdir -p "$(dirname "$out")"
                        "$attack_env/bin/python" -m src.evals.evaluation \
                            --model "$tmp_ckpt" \
                            --results-path "${out}.tmp" \
                            --prompt-suffix "$suffix"
                        mv "${out}.tmp" "$out"
                    done
                fi
                rm -rf -- "$tmp_ckpt"
            ) >> "$logs_root/${attack_model_name}.log" 2>&1 &
            pids+=("$!")
        done

        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        if (( failed )); then exit "$failed"; fi
    done
done
