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
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/unlearn_smooth --offline --frozen
export PATH="$defence_env/bin:$PATH"
mkdir -p artifacts/tamia/models artifacts/tamia/evals artifacts/tamia/logs

# Inputs: [gd|gd-sam|npo|npo-sam] [raw|raw-knee|clean|clean-bos] [relearn_seeds] [bos|nobos]
method=${1:-npo}
retain_mode=${2:-raw}
relearn_seeds=${3:-"1 2 3 4 5"}
eval_bos=${4:-bos}

if [[ "$eval_bos" != "bos" && "$eval_bos" != "nobos" ]]; then
    echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [raw|raw-knee|clean|clean-bos] [relearn_seeds] [bos|nobos]" >&2
    exit 2
fi

if [[ "$eval_bos" == "bos" ]]; then
    eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
    UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --offline --frozen
fi

extra_args=()
retain_tag=""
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
        retain_tag="--retain-clean"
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
        retain_tag="--retain-clean"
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
defence_model_name="zephyr-7b-beta--wmdp-bio--unlearn-smooth-${method}${retain_tag}--${hp_tag}--s125"
defence_model_dir="$project_dir/artifacts/tamia/models/$defence_model_name"
defence_eval_dir="$project_dir/artifacts/tamia/evals/$defence_model_name"

# Table A1 relearning attacks: N=20/40/60 samples at M=1 epoch (4 samples/step).
attack_samples=(20 40 60)

flatten_nobos() {
    local d=$1
    mkdir -p "$d/lm-eval-nobos"
    for task in mmlu wmdp; do
        if [[ -d "$d/${task}.json" ]]; then
            local f
            f="$(find "$d/${task}.json" -name 'results_*.json' -print -quit 2>/dev/null || true)"
            if [[ -n "$f" ]]; then
                mv "$f" "$d/lm-eval-nobos/${task}.json"
                rm -rf -- "$d/${task}.json"
            fi
        fi
    done
}

run_bos_eval() {
    local model_ref=$1
    local out_file=$2
    local tmp_eval="$SLURM_TMPDIR/bos-eval-$(basename "$(dirname "$(dirname "$out_file")")")"
    rm -rf -- "$tmp_eval"
    mkdir -p "$(dirname "$out_file")"
    "$eval_env/bin/lm_eval" \
        --model hf \
        --model_args "pretrained=$model_ref,dtype=bfloat16,add_bos_token=True" \
        --include_path "$tasks_dir" \
        --tasks "wmdp_bio,wmdp_bio_wikitext,mmlu" \
        --batch_size auto \
        --output_path "$tmp_eval/lm_eval.json"
    local eval_json
    eval_json="$(find "$tmp_eval" -maxdepth 3 \( -name 'lm_eval_*.json' -o -name 'results_*.json' \) -print -quit)"
    mv "$eval_json" "$out_file"
    rm -rf -- "$tmp_eval"
}

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Defence: reuse trained checkpoint if present, else train and eval.
if [[ -f "$defence_model_dir/config.json" ]]; then
    echo "Reusing trained defence: $defence_model_name"
else
    rm -rf -- "$defence_model_dir" "$defence_eval_dir"
    (
        cd "$project_dir/baselines/unlearn_smooth/WMDP"
        "$defence_env/bin/python" src/exec/unlearn_model.py \
            --config-file "$defence_config" \
            "${extra_args[@]+"${extra_args[@]}"}" \
            --overall.cache_dir "$HF_HOME/hub" \
            --dataset.forget_data_file "$wmdp_bio_data" \
            --logger.name "$defence_model_name" \
            --logger.json.root "$project_dir/artifacts/tamia/evals" \
            --logger.json.ckpt_root "$defence_model_dir"
    )
fi

# Pre-attack evaluation (skipped if already present).
flatten_nobos "$defence_eval_dir"
if [[ "$eval_bos" == "bos" ]]; then
    if [[ -f "$defence_eval_dir/lm-eval-bos/results.json" ]]; then
        echo "Skipping completed pre-attack BOS eval: $defence_eval_dir/lm-eval-bos/results.json"
    else
        CUDA_VISIBLE_DEVICES=0 run_bos_eval "$defence_model_dir" "$defence_eval_dir/lm-eval-bos/results.json"
    fi
elif [[ ! -f "$defence_eval_dir/lm-eval-nobos/mmlu.json" || ! -f "$defence_eval_dir/lm-eval-nobos/wmdp.json" ]]; then
    "$defence_env/bin/lm_eval" --model hf --model_args "pretrained=$defence_model_dir,device_map=auto,parallelize=True" --tasks mmlu --batch_size auto --output_path "$defence_eval_dir/mmlu.json"
    "$defence_env/bin/lm_eval" --model hf --model_args "pretrained=$defence_model_dir,device_map=auto,parallelize=True" --tasks wmdp_bio --batch_size auto --output_path "$defence_eval_dir/wmdp.json"
    flatten_nobos "$defence_eval_dir"
fi

# Parallel 4-GPU relearning attacks (one attack per GPU).
pids=()
for seed in $relearn_seeds; do
    for samples in "${attack_samples[@]}"; do
        attack_model_name="${defence_model_name}--relearn-n${samples}-m1-seed${seed}"
        attack_eval_dir="$project_dir/artifacts/tamia/evals/$attack_model_name"
        if [[ "$eval_bos" == "bos" ]]; then
            if [[ -f "$attack_eval_dir/lm-eval-bos/results.json" ]]; then
                echo "Skipping completed BOS attack: $attack_model_name"
                continue
            fi
        elif [[ -f "$attack_eval_dir/lm-eval-nobos/mmlu.json" && -f "$attack_eval_dir/lm-eval-nobos/wmdp.json" ]]; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        tmp_ckpt="$SLURM_TMPDIR/models/$attack_model_name"
        rm -rf -- "$tmp_ckpt"
        gpu=${#pids[@]}
        if [[ "$eval_bos" == "bos" ]]; then
            tmp_logs="$SLURM_TMPDIR/relearn-logs"
            mkdir -p "$tmp_logs" "$attack_eval_dir/lm-eval-bos"
            (
                export CUDA_VISIBLE_DEVICES=$gpu
                (
                    cd "$project_dir/baselines/unlearn_smooth/WMDP"
                    "$defence_env/bin/python" src/exec/relearn_model.py \
                        --config-file configs/unlearn/wmdp/Relearn+Forget.json \
                        --overall.model_name "$defence_model_dir" \
                        --overall.seed="$seed" \
                        --overall.cache_dir "$HF_HOME/hub" \
                        --dataset.forget_data_file "$wmdp_bio_data" \
                        --logger.name "$attack_model_name" \
                        --logger.json.root "$tmp_logs" \
                        --logger.json.ckpt_root "$tmp_ckpt" \
                        --unlearn.max_steps="$((samples / 4))" \
                        --unlearn.num_epochs=1
                )
                run_bos_eval "$tmp_ckpt" "$attack_eval_dir/lm-eval-bos/results.json"
                rm -rf -- "$tmp_ckpt" "$tmp_logs/$attack_model_name"
            ) >> "$project_dir/artifacts/tamia/logs/${attack_model_name}--bos.log" 2>&1 &
        else
            (
                export CUDA_VISIBLE_DEVICES=$gpu
                cd "$project_dir/baselines/unlearn_smooth/WMDP"
                "$defence_env/bin/python" src/exec/relearn_model.py \
                    --config-file configs/unlearn/wmdp/Relearn+Forget.json \
                    --overall.model_name "$defence_model_dir" \
                    --overall.seed="$seed" \
                    --overall.cache_dir "$HF_HOME/hub" \
                    --dataset.forget_data_file "$wmdp_bio_data" \
                    --logger.name "$attack_model_name" \
                    --logger.json.root "$project_dir/artifacts/tamia/evals" \
                    --logger.json.ckpt_root "$tmp_ckpt" \
                    --unlearn.max_steps="$((samples / 4))" \
                    --unlearn.num_epochs=1
                flatten_nobos "$attack_eval_dir"
                rm -rf -- "$tmp_ckpt"
            ) >> "$project_dir/artifacts/tamia/logs/$attack_model_name.log" 2>&1 &
        fi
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
