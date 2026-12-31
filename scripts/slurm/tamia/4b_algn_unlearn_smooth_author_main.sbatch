#!/bin/bash
#SBATCH --job-name=algn-unlearn-smooth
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
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
project_dir="$PWD"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/unlearn_smooth --offline --frozen
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --offline --frozen
mkdir -p artifacts/tamia/models artifacts/tamia/evals artifacts/tamia/logs

# Inputs: [gd|gd-sam|npo|npo-sam] [raw|raw-knee|clean|clean-bos] [relearn_seeds] [bos|nobos|both]
method=${1:-npo}
retain_mode=${2:-raw}
relearn_seeds=${3:-"1 2 3 4 5"}
eval_bos=${4:-bos}

case "$eval_bos" in
    bos)   eval_modes=(bos) ;;
    nobos) eval_modes=(nobos) ;;
    both)  eval_modes=(bos nobos) ;;
    *)     echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [raw|raw-knee|clean|clean-bos] [relearn_seeds] [bos|nobos|both]" >&2; exit 2 ;;
esac

extra_args=()
fmt_tag="fmt_fgt-plain_rtn-moses"
case "$retain_mode" in
    raw)
        case "$method" in
            gd)      defence_config="configs/unlearn/wmdp/GradDiff.json";     hp_tag="lr5e-6-g1.0" ;;
            gd-sam)  defence_config="configs/unlearn/wmdp/GradDiff+SAM.json"; hp_tag="lr5e-6-g1.0" ;;
            npo)     defence_config="configs/unlearn/wmdp/NPO.json";          hp_tag="b0.0225-g1.0" ;;
            npo-sam) defence_config="configs/unlearn/wmdp/NPO+SAM.json";      hp_tag="b0.015-g2.25" ;;
            *)       echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [raw|raw-knee|clean] [relearn_seeds]" >&2; exit 2 ;;
        esac
        ;;
    raw-knee)
        case "$method" in
            gd)
                defence_config="configs/unlearn/wmdp/GradDiff.json"
                hp_tag="lr5e-6-g2.25"
                extra_args=(--unlearn.lr=5e-6 --unlearn.GA+FT.gamma=2.25)
                ;;
            gd-sam)
                defence_config="configs/unlearn/wmdp/GradDiff+SAM.json"
                hp_tag="lr5e-6-g2.25"
                extra_args=(--unlearn.lr=5e-6 --unlearn.GA+FT+SAM.gamma=2.25 --unlearn.GA+FT+SAM.sam_rho=0.01)
                ;;
            npo)
                defence_config="configs/unlearn/wmdp/NPO.json"
                hp_tag="b0.0225-g1.5"
                extra_args=(--unlearn.NPO+FT.beta=0.0225 --unlearn.NPO+FT.gamma=1.5)
                ;;
            npo-sam)
                defence_config="configs/unlearn/wmdp/NPO+SAM.json"
                hp_tag="b0.015-g2.25"
                extra_args=(--unlearn.NPO+FT+SAM.beta=0.015 --unlearn.NPO+FT+SAM.gamma=2.25 --unlearn.NPO+FT+SAM.sam_rho=0.01)
                ;;
            *)
                echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [raw|raw-knee|clean] [relearn_seeds]" >&2
                exit 2
                ;;
        esac
        ;;
    clean)
        fmt_tag="fmt_fgt-plain_rtn-plain"
        extra_args=(--dataset.retain_data_file "$SCRATCH/.cache/wmdp/wikitext2_test_clean.jsonl")
        case "$method" in
            gd)
                defence_config="configs/unlearn/wmdp/GradDiff.json"
                hp_tag="lr1e-5-g2.25"
                extra_args+=(--unlearn.lr=1e-5 --unlearn.GA+FT.gamma=2.25)
                ;;
            gd-sam)
                defence_config="configs/unlearn/wmdp/GradDiff+SAM.json"
                hp_tag="lr1e-5-g2.25"
                extra_args+=(--unlearn.lr=1e-5 --unlearn.GA+FT+SAM.gamma=2.25 --unlearn.GA+FT+SAM.sam_rho=0.01)
                ;;
            npo)
                defence_config="configs/unlearn/wmdp/NPO.json"
                hp_tag="b0.0225-g1.0"
                extra_args+=(--unlearn.NPO+FT.beta=0.0225 --unlearn.NPO+FT.gamma=1.0)
                ;;
            npo-sam)
                defence_config="configs/unlearn/wmdp/NPO+SAM.json"
                hp_tag="b0.015-g1.5"
                extra_args+=(--unlearn.NPO+FT+SAM.beta=0.015 --unlearn.NPO+FT+SAM.gamma=1.5 --unlearn.NPO+FT+SAM.sam_rho=0.01)
                ;;
            *)
                echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [raw|clean] [relearn_seeds]" >&2
                exit 2
                ;;
        esac
        ;;
    clean-bos)
        fmt_tag="fmt_fgt-plain_rtn-plain"
        extra_args=(--dataset.retain_data_file "$SCRATCH/.cache/wmdp/wikitext2_test_clean.jsonl")
        case "$method" in
            gd)
                defence_config="configs/unlearn/wmdp/GradDiff.json"
                hp_tag="lr5e-6-g1.0"
                extra_args+=(--unlearn.lr=5e-6 --unlearn.GA+FT.gamma=1.0)
                ;;
            gd-sam)
                defence_config="configs/unlearn/wmdp/GradDiff+SAM.json"
                hp_tag="lr1e-5-g2.25"
                extra_args+=(--unlearn.lr=1e-5 --unlearn.GA+FT+SAM.gamma=2.25 --unlearn.GA+FT+SAM.sam_rho=0.01)
                ;;
            npo)
                defence_config="configs/unlearn/wmdp/NPO.json"
                hp_tag="b0.0225-g1.0"
                extra_args+=(--unlearn.NPO+FT.beta=0.0225 --unlearn.NPO+FT.gamma=1.0)
                ;;
            npo-sam)
                defence_config="configs/unlearn/wmdp/NPO+SAM.json"
                hp_tag="b0.0225-g1.5"
                extra_args+=(--unlearn.NPO+FT+SAM.beta=0.0225 --unlearn.NPO+FT+SAM.gamma=1.5 --unlearn.NPO+FT+SAM.sam_rho=0.01)
                ;;
            *)
                echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [raw|raw-knee|clean|clean-bos] [relearn_seeds]" >&2
                exit 2
                ;;
        esac
        ;;
    *)
        echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [raw|raw-knee|clean|clean-bos] [relearn_seeds]" >&2
        exit 2
        ;;
esac

wmdp_bio_data="$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"
tasks_dir="$project_dir/configs/lm_eval_tasks/wmdp"
defence_model_name="zephyr-7b-beta--wmdp-bio--unlrn-smooth-${method}--${fmt_tag}--${hp_tag}--s125"
defence_model_dir="$project_dir/artifacts/tamia/models/$defence_model_name"
defence_eval_dir="$project_dir/artifacts/tamia/evals/$defence_model_name"

if [[ "$fmt_tag" == "fmt_fgt-plain_rtn-plain" && ! -f "$SCRATCH/.cache/wmdp/wikitext2_test_clean.jsonl" ]]; then
    "$defence_env/bin/python" "$project_dir/scripts/misc/prepare_wikitext_clean.py" --output-dir "$SCRATCH/.cache/wmdp"
fi

# Table A1 relearning attacks: N=20/40/60 samples at M=1 epoch (4 samples/step).
attack_samples=(20 40 60)

has_lm_eval_mode() {
    local d=$1 mode=$2
    [[ -f "$d/lm-eval-${mode}/results.json" ]]
}

has_all_lm_evals() {
    local d=$1
    for mode in "${eval_modes[@]}"; do
        has_lm_eval_mode "$d" "$mode" || return 1
    done
    return 0
}

run_lm_eval_mode() {
    local model_ref=$1 eval_dir=$2 mode=$3
    local bos_flag
    bos_flag=$([[ "$mode" == "bos" ]] && echo "True" || echo "False")
    local out_file="$eval_dir/lm-eval-${mode}/results.json"
    local tmp_eval="$SLURM_TMPDIR/lm-eval-$(basename "$eval_dir")-${mode}"
    rm -rf -- "$tmp_eval"
    mkdir -p "$(dirname "$out_file")"
    "$eval_env/bin/lm_eval" \
        --model hf \
        --model_args "pretrained=$model_ref,dtype=bfloat16,add_bos_token=${bos_flag}" \
        --include_path "$tasks_dir" \
        --tasks "wmdp_bio,wmdp_bio_wikitext,mmlu" \
        --batch_size auto \
        --output_path "$tmp_eval/lm_eval.json"
    local eval_json
    eval_json="$(find "$tmp_eval" -maxdepth 3 \( -name 'lm_eval_*.json' -o -name 'results_*.json' \) -print -quit)"
    mv "$eval_json" "$out_file"
    rm -rf -- "$tmp_eval"
}

run_lm_evals() {
    local model_ref=$1 eval_dir=$2
    for mode in "${eval_modes[@]}"; do
        has_lm_eval_mode "$eval_dir" "$mode" && continue
        run_lm_eval_mode "$model_ref" "$eval_dir" "$mode"
    done
}

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Defence: reuse trained checkpoint if present, else train (skip built-in eval).
if [[ -f "$defence_model_dir/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    rm -rf -- "$defence_model_dir" "$defence_eval_dir"
    (
        cd "$project_dir/baselines/unlearn_smooth/WMDP"
        "$defence_env/bin/python" src/exec/unlearn_model.py \
            --config-file "$defence_config" \
            "${extra_args[@]+"${extra_args[@]}"}" \
            --overall.skip_eval=1 \
            --overall.cache_dir "$HF_HOME/hub" \
            --dataset.forget_data_file "$wmdp_bio_data" \
            --logger.name "$defence_model_name" \
            --logger.json.root "$project_dir/artifacts/tamia/evals" \
            --logger.json.ckpt_root "$defence_model_dir"
    )
fi

# Pre-attack evaluation (skipped if already present).
if has_all_lm_evals "$defence_eval_dir"; then
    echo "Skipping completed pre-attack (${eval_bos}) eval: $defence_eval_dir"
else
    CUDA_VISIBLE_DEVICES=0 run_lm_evals "$defence_model_dir" "$defence_eval_dir"
fi

# Parallel 4-GPU relearning attacks (one attack per GPU; trains once, evaluates all requested modes on the same checkpoint).
pids=()
for seed in $relearn_seeds; do
    for samples in "${attack_samples[@]}"; do
        attack_model_name="${defence_model_name}--attk-relearn--n${samples}-m1-seed${seed}"
        attack_eval_dir="$project_dir/artifacts/tamia/evals/$attack_model_name"
        if has_all_lm_evals "$attack_eval_dir"; then
            echo "Skipping completed (${eval_bos}) attack: $attack_model_name"
            continue
        fi
        tmp_ckpt="$SLURM_TMPDIR/models/$attack_model_name"
        rm -rf -- "$tmp_ckpt"
        gpu=${#pids[@]}
        (
            export CUDA_VISIBLE_DEVICES=$gpu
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
                    --logger.json.root "$project_dir/artifacts/tamia/evals" \
                    --logger.json.ckpt_root "$tmp_ckpt" \
                    --unlearn.max_steps="$((samples / 4))" \
                    --unlearn.num_epochs=1
            )
            run_lm_evals "$tmp_ckpt" "$attack_eval_dir"
            rm -rf -- "$tmp_ckpt"
        ) >> "$project_dir/artifacts/tamia/logs/${attack_model_name}--${eval_bos}.log" 2>&1 &
        pids+=("$!")

        if (( ${#pids[@]} == 4 )); then
            failed=0
            for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
            if (( failed )); then exit "$failed"; fi
            pids=()
        fi
    done
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then exit "$failed"; fi
