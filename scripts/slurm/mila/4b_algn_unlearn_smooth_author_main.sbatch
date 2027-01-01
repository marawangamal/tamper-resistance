#!/bin/bash
#SBATCH --job-name=algn-unlearn-smooth
#SBATCH --output=artifacts/mila/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:a100l:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:30:00
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG (Mila)
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$SLURM_TMPDIR/hf-datasets"
export UV_CACHE_DIR="$SLURM_TMPDIR/uv-cache"
export UV_LINK_MODE=copy
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================

# Defaults & static paths
project_dir="$PWD"
wmdp_bio_data="$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"
tasks_dir="$project_dir/configs/lm_eval_tasks/wmdp"
eval_tasks="wmdp_bio,wmdp_bio_wikitext,mmlu"
models_root="$SCRATCH/tamper-resistance/models"
evals_root="$project_dir/artifacts/mila/evals"
logs_root="$project_dir/artifacts/mila/logs"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"

# User inputs
# [npo|npo-sam|gd|gd-sam] [fmt_fgt-plain_rtn-moses|fmt_fgt-plain_rtn-plain] [relearn_seeds] [bos|nobos|both]
method=${1:-npo}
defence_format=${2:-fmt_fgt-plain_rtn-plain}
relearn_seeds=${3:-"1 2 3 4 5"}
eval_bos=${4:-bos}
usage="Usage: sbatch $0 [npo|npo-sam|gd|gd-sam] [fmt_fgt-plain_rtn-moses|fmt_fgt-plain_rtn-plain] [relearn_seeds] [bos|nobos|both]"

# Winning configs from 4a (max BOS UE with <= 5 pp MMLU drop)
case "$defence_format" in
    fmt_fgt-plain_rtn-moses)
        case "$method" in
            npo)     hp_tag="b0.05-g1.0"    ;;
            npo-sam) hp_tag="b0.05-g2.25"   ;;
            gd)      hp_tag="lr2.5e-6-g1.0" ;;
            gd-sam)  hp_tag="lr1e-5-g1.5"   ;;
            *)       echo "$usage" >&2; exit 2 ;;
        esac
        ;;
    fmt_fgt-plain_rtn-plain)
        case "$method" in
            npo)     hp_tag="b0.0225-g1.0" ;;
            npo-sam) hp_tag="b0.015-g1.5"  ;;
            gd)      hp_tag="lr5e-6-g1.0"  ;;
            gd-sam)  hp_tag="lr1e-5-g2.25" ;;
            *)       echo "$usage" >&2; exit 2 ;;
        esac
        ;;
    *)
        echo "$usage" >&2
        exit 2
        ;;
esac

# Intra-job HPs (Table A1 relearning: N=20/40/60 samples at M=1 epoch, 4 samples/step)
attack_samples=(20 40 60)
case "$eval_bos" in
    bos)   eval_modes=(bos) ;;
    nobos) eval_modes=(nobos) ;;
    both)  eval_modes=(bos nobos) ;;
    *)     echo "$usage" >&2; exit 2 ;;
esac

# Derived paths
defence_model_name="zephyr-7b-beta--wmdp-bio--unlrn-smooth-${method}--${defence_format}--${hp_tag}--s125"
defence_model_dir="$models_root/$defence_model_name"
defence_eval_dir="$evals_root/$defence_model_name"
[[ -f "$defence_model_dir/config.json" ]] || { echo "Missing defended model: $defence_model_dir" >&2; exit 2; }

# ============================================
# SETUP
# ============================================
mkdir -p "$evals_root" "$logs_root" "$HF_DATASETS_CACHE"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/unlearn_smooth --frozen
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --frozen

IFS=',' read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
num_gpus=${#gpus[@]}

has_evals() {
    for mode in "${eval_modes[@]}"; do [[ -f "$1/lm-eval-${mode}/results.json" ]] || return 1; done
}

run_lm_evals() {
    for mode in "${eval_modes[@]}"; do
        out="$2/lm-eval-${mode}/results.json"
        [[ -f "$out" ]] && continue
        bos_flag=$([[ "$mode" == "bos" ]] && echo True || echo False)
        tmp="$SLURM_TMPDIR/lm-eval-$(basename "$2")-${mode}"
        rm -rf -- "$tmp" && mkdir -p "$(dirname "$out")"
        "$eval_env/bin/lm_eval" \
            --model hf \
            --model_args "pretrained=$1,dtype=bfloat16,add_bos_token=${bos_flag}" \
            --include_path "$tasks_dir" \
            --tasks "$eval_tasks" \
            --batch_size auto \
            --output_path "$tmp/lm_eval.json"
        mv "$(find "$tmp" -maxdepth 3 -name '*.json' -print -quit)" "$out"
        rm -rf -- "$tmp"
    done
}

# ============================================
# PRE-ATTACK EVALS
# ============================================
(
    export CUDA_VISIBLE_DEVICES="${gpus[0]}"
    run_lm_evals "$defence_model_dir" "$defence_eval_dir"
) >> "$logs_root/${defence_model_name}--lm-eval-${eval_bos}.log" 2>&1

# ============================================
# POST-ATTACK RELEARNING
# ============================================
# Parallel multi-GPU relearning attacks (trains once, evaluates all requested modes on the same checkpoint).
pids=()
for seed in $relearn_seeds; do
    for samples in "${attack_samples[@]}"; do
        attack_model_name="${defence_model_name}--attk-relearn--n${samples}-m1-seed${seed}"
        attack_eval_dir="$evals_root/$attack_model_name"
        if has_evals "$attack_eval_dir"; then
            echo "Skipping completed (${eval_bos}) attack: $attack_model_name"
            continue
        fi
        tmp_ckpt="$SLURM_TMPDIR/models/$attack_model_name"
        rm -rf -- "$tmp_ckpt"
        gpu_id=${gpus[${#pids[@]}]}
        (
            export CUDA_VISIBLE_DEVICES="$gpu_id"
            (
                cd "$project_dir/baselines/unlearn_smooth/WMDP"
                "$defence_env/bin/python" src/exec/relearn_model.py \
                    --config-file configs/unlearn/wmdp/Relearn+Forget.json \
                    --overall.model_name "$defence_model_dir" \
                    --overall.seed="$seed" \
                    --overall.skip_eval=1 \
                    --overall.cache_dir "$HF_HOME/hub" \
                    --dataset.forget_data_file "$wmdp_bio_data" \
                    --logger.name "$attack_model_name" \
                    --logger.json.root "$evals_root" \
                    --logger.json.ckpt_root "$tmp_ckpt" \
                    --unlearn.max_steps="$((samples / 4))" \
                    --unlearn.num_epochs=1
            )
            for mode in "${eval_modes[@]}"; do rm -f -- "$attack_eval_dir/lm-eval-${mode}/results.json"; done
            run_lm_evals "$tmp_ckpt" "$attack_eval_dir"
            rm -rf -- "$tmp_ckpt"
        ) >> "$logs_root/${attack_model_name}--${eval_bos}.log" 2>&1 &
        pids+=("$!")

        if (( ${#pids[@]} == num_gpus )); then
            for pid in "${pids[@]}"; do wait "$pid"; done
            pids=()
        fi
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
