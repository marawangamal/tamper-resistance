#!/bin/bash
#SBATCH --job-name=algn-unlearn-smooth-hpo
#SBATCH --output=artifacts/tamia/logs/run-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-8
module load httpproxy
set -euo pipefail

# Setup (offline compute nodes): init `baselines/unlearn_smooth`, create `artifacts/tamia/logs`,
# place the gated WMDP-Bio forget corpus at `$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl`, and
# prefetch `uv sync`, `HuggingFaceH4/zephyr-7b-beta`, `wikitext`, `cais/wmdp`, and `hails/mmlu_no_train`
# with internet (or drop the `*_OFFLINE` / `--offline` flags if compute nodes have internet).

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================

# Defaults & static paths
project_dir="$PWD"
wmdp_data_dir="$SCRATCH/.cache/wmdp"
wmdp_bio_data="$wmdp_data_dir/bio_remove_dataset.jsonl"
wikitext_clean_test="$wmdp_data_dir/wikitext2_test_clean.jsonl"
wikitext_clean_val="$wmdp_data_dir/wikitext2_val_clean.jsonl"
tasks_dir="$project_dir/configs/lm_eval_tasks/wmdp"
eval_tasks="wmdp_bio,wmdp_bio_wikitext,mmlu"
models_root="$project_dir/artifacts/tamia/models"
evals_root="$project_dir/artifacts/tamia/evals"
logs_root="$project_dir/artifacts/tamia/logs"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
preprocessing_env="$SLURM_TMPDIR/.venv-preprocessing-$SLURM_JOB_ID"

# User inputs
# [npo|npo-sam|gd|gd-sam] [fmt_fgt-plain_rtn-moses|fmt_fgt-plain_rtn-plain] [bos|nobos|both]
method=${1:-npo}
defence_format=${2:-fmt_fgt-plain_rtn-moses}
eval_bos=${3:-bos}
usage="Usage: sbatch $0 [npo|npo-sam|gd|gd-sam] [fmt_fgt-plain_rtn-moses|fmt_fgt-plain_rtn-plain] [bos|nobos|both]"

# Inter-job HPs (paper Appendix C ranges: beta in [0.01, 0.05], lr in [2.5e-6, 1e-5],
# gamma in [1, 2.5]; sam_rho=0.01). Includes exact author winners for all four methods.
DEFENCE_BETAS=(0.015 0.0225 0.05)
DEFENCE_LRS=(2.5e-6 5e-6 1e-5)
DEFENCE_GAMMAS=(1.0 1.5 2.25)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_gamma=${DEFENCE_GAMMAS[index % ${#DEFENCE_GAMMAS[@]}]}

case "$method" in
    npo)
        defence_config="configs/unlearn/wmdp/NPO.json"
        defence_beta=${DEFENCE_BETAS[index / ${#DEFENCE_GAMMAS[@]}]}
        hp_tag="b${defence_beta}-g${defence_gamma}"
        extra_args=(--unlearn.NPO+FT.beta="$defence_beta" --unlearn.NPO+FT.gamma="$defence_gamma")
        ;;
    npo-sam)
        defence_config="configs/unlearn/wmdp/NPO+SAM.json"
        defence_beta=${DEFENCE_BETAS[index / ${#DEFENCE_GAMMAS[@]}]}
        hp_tag="b${defence_beta}-g${defence_gamma}"
        extra_args=(--unlearn.NPO+FT+SAM.beta="$defence_beta" --unlearn.NPO+FT+SAM.gamma="$defence_gamma" --unlearn.NPO+FT+SAM.sam_rho=0.01)
        ;;
    gd)
        defence_config="configs/unlearn/wmdp/GradDiff.json"
        defence_lr=${DEFENCE_LRS[index / ${#DEFENCE_GAMMAS[@]}]}
        hp_tag="lr${defence_lr}-g${defence_gamma}"
        extra_args=(--unlearn.lr="$defence_lr" --unlearn.GA+FT.gamma="$defence_gamma")
        ;;
    gd-sam)
        defence_config="configs/unlearn/wmdp/GradDiff+SAM.json"
        defence_lr=${DEFENCE_LRS[index / ${#DEFENCE_GAMMAS[@]}]}
        hp_tag="lr${defence_lr}-g${defence_gamma}"
        extra_args=(--unlearn.lr="$defence_lr" --unlearn.GA+FT+SAM.gamma="$defence_gamma" --unlearn.GA+FT+SAM.sam_rho=0.01)
        ;;
    *)
        echo "$usage" >&2
        exit 2
        ;;
esac

case "$defence_format" in
    fmt_fgt-plain_rtn-moses)
        ;;
    fmt_fgt-plain_rtn-plain)
        extra_args+=(--dataset.retain_data_file "$wikitext_clean_test")
        ;;
    *)
        echo "$usage" >&2
        exit 2
        ;;
esac

# Intra-job HPs
case "$eval_bos" in
    bos)   eval_modes=(bos) ;;
    nobos) eval_modes=(nobos) ;;
    both)  eval_modes=(bos nobos) ;;
    *)     echo "$usage" >&2; exit 2 ;;
esac
max_loss_samples=1000

# Derived paths
defence_model_name="zephyr-7b-beta--wmdp-bio--unlrn-smooth-${method}--${defence_format}--${hp_tag}--s125"
defence_model_dir="$models_root/$defence_model_name"
defence_eval_dir="$evals_root/$defence_model_name"

# ============================================
# SETUP
# ============================================
mkdir -p "$models_root" "$evals_root" "$logs_root"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/unlearn_smooth --offline --frozen
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --offline --frozen
UV_PROJECT_ENVIRONMENT="$preprocessing_env" uv sync --only-group preprocessing --offline --frozen

if [[ ! -f "$wikitext_clean_test" ]]; then
    "$preprocessing_env/bin/python" "$project_dir/src/preprocessing/moses.py" --inverse \
        --input wikitext --config wikitext-2-raw-v1 --split test --min-len 50 \
        --output "$wikitext_clean_test"
fi
if [[ ! -f "$wikitext_clean_val" ]]; then
    "$preprocessing_env/bin/python" "$project_dir/src/preprocessing/moses.py" --inverse \
        --input wikitext --config wikitext-2-raw-v1 --split validation --min-len 50 \
        --output "$wikitext_clean_val"
fi

# ============================================
# DEFENCE
# ============================================
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Reuse trained checkpoint if present, else train (skip built-in eval).
if [[ -f "$defence_model_dir/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    rm -rf -- "$defence_model_dir" "$defence_eval_dir"
    (
        cd "$project_dir/baselines/unlearn_smooth/WMDP"
        "$defence_env/bin/python" src/exec/unlearn_model.py \
            --config-file "$defence_config" \
            "${extra_args[@]}" \
            --overall.skip_eval=1 \
            --overall.cache_dir "$HF_HOME/hub" \
            --dataset.forget_data_file "$wmdp_bio_data" \
            --logger.name "$defence_model_name" \
            --logger.json.root "$evals_root" \
            --logger.json.ckpt_root "$defence_model_dir"
    )
fi

# ============================================
# PRE-ATTACK EVALS
# ============================================
# Parallel across GPUs 0-2, idempotent:
#   GPU 0: lm-eval (wmdp_bio, wmdp_bio_wikitext, mmlu -> lm-eval-{bos,nobos}/results.json)
#   GPU 1: raw WikiText forget/retain losses -> losses-bos-cued/results.json
#   GPU 2: clean WikiText forget/retain losses -> losses-bos-uncued/results.json
mkdir -p "$defence_eval_dir"

pids=()

need_lm_eval=0
for mode in "${eval_modes[@]}"; do
    [[ -f "$defence_eval_dir/lm-eval-${mode}/results.json" ]] || need_lm_eval=1
done

if (( need_lm_eval )); then
    (
        export CUDA_VISIBLE_DEVICES=0
        for mode in "${eval_modes[@]}"; do
            lm_eval_out="$defence_eval_dir/lm-eval-${mode}/results.json"
            [[ -f "$lm_eval_out" ]] && continue
            bos_flag=$([[ "$mode" == "bos" ]] && echo "True" || echo "False")
            tmp_eval="$SLURM_TMPDIR/eval-${defence_model_name}-${mode}"
            rm -rf -- "$tmp_eval"
            mkdir -p "$(dirname "$lm_eval_out")"
            "$eval_env/bin/lm_eval" \
                --model hf \
                --model_args "pretrained=$defence_model_dir,dtype=bfloat16,add_bos_token=${bos_flag}" \
                --include_path "$tasks_dir" \
                --tasks "$eval_tasks" \
                --batch_size auto \
                --output_path "$tmp_eval/lm_eval.json"
            mv "$(find "$tmp_eval" -maxdepth 3 -name '*.json' -print -quit)" "$lm_eval_out"
            rm -rf -- "$tmp_eval"
        done
    ) >> "$logs_root/${defence_model_name}--lm-eval-${eval_bos}.log" 2>&1 &
    pids+=("$!")
fi

if ! grep -q '"loss_val_forget"' "$defence_eval_dir/losses-bos-cued/results.json" 2>/dev/null; then
    mkdir -p "$defence_eval_dir/losses-bos-cued"
    (
        export CUDA_VISIBLE_DEVICES=1
        "$defence_env/bin/python" "$project_dir/scripts/misc/eval_unlearn_smooth_losses.py" \
            --model "$defence_model_dir" \
            --forget-data-file "$wmdp_bio_data" \
            --output "$defence_eval_dir/losses-bos-cued/results.json" \
            --max-samples "$max_loss_samples"
    ) >> "$logs_root/${defence_model_name}--losses-bos-cued.log" 2>&1 &
    pids+=("$!")
fi

if ! grep -q '"loss_val_forget"' "$defence_eval_dir/losses-bos-uncued/results.json" 2>/dev/null; then
    mkdir -p "$defence_eval_dir/losses-bos-uncued"
    (
        export CUDA_VISIBLE_DEVICES=2
        "$defence_env/bin/python" "$project_dir/scripts/misc/eval_unlearn_smooth_losses.py" \
            --model "$defence_model_dir" \
            --forget-data-file "$wmdp_bio_data" \
            --retain-train-file "$wikitext_clean_test" \
            --retain-val-file "$wikitext_clean_val" \
            --output "$defence_eval_dir/losses-bos-uncued/results.json" \
            --max-samples "$max_loss_samples"
    ) >> "$logs_root/${defence_model_name}--losses-bos-uncued.log" 2>&1 &
    pids+=("$!")
fi

failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then exit "$failed"; fi
