#!/bin/bash
#SBATCH --job-name=relearn-us-bos
#SBATCH --output=artifacts/tamia/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:30:00
set -euo pipefail

# Self-contained Unlearn-Smooth BOS evaluation + 5-seed M=1 relearning attack script.
# Part 1: Pre-attack BOS eval (wmdp_bio, wmdp_bio_wikitext, mmlu) on the defence checkpoint (skipped if done).
# Part 2: 5-seed M=1 relearning attacks (N=20/40/60) via baselines/unlearn_smooth relearn_model.py,
#         followed by BOS lm_eval (wmdp_bio, mmlu) in the root eval venv (matching 4e pre-attack evals).
#
# Inputs: [gd|gd-sam|npo|npo-sam] [clean|raw] [relearn_seeds]
method=${1:-npo}
retain_mode=${2:-clean}
relearn_seeds=${3:-"1 2 3 4 5"}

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
project_dir="$PWD"
if [[ ! -f "$project_dir/baselines/unlearn_smooth/pyproject.toml" ]]; then
    echo "Missing baselines/unlearn_smooth submodule; run: git submodule update --init baselines/unlearn_smooth" >&2
    exit 1
fi

defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/unlearn_smooth --offline --frozen
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --offline --frozen
mkdir -p artifacts/tamia/evals artifacts/tamia/logs

retain_tag=""
case "$retain_mode" in
    clean)
        retain_tag="--retain-clean"
        case "$method" in
            npo)     hp_tag="b0.0225-g1.0" ;;
            npo-sam) hp_tag="b0.0225-g1.5" ;;
            gd)      hp_tag="lr5e-6-g1.0" ;;
            gd-sam)  hp_tag="lr1e-5-g2.25" ;;
            *)       echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [clean|raw] [relearn_seeds]" >&2; exit 2 ;;
        esac
        ;;
    raw)
        case "$method" in
            npo)     hp_tag="b0.0225-g1.5" ;;
            npo-sam) hp_tag="b0.015-g2.25" ;;
            gd)      hp_tag="lr5e-6-g2.25" ;;
            gd-sam)  hp_tag="lr5e-6-g2.25" ;;
            *)       echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [clean|raw] [relearn_seeds]" >&2; exit 2 ;;
        esac
        ;;
    *)
        echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [clean|raw] [relearn_seeds]" >&2
        exit 2
        ;;
esac

wmdp_bio_data="$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"
tasks_dir="$project_dir/configs/lm_eval_tasks/wmdp"
defence_model_name="zephyr-7b-beta--wmdp-bio--unlearn-smooth-${method}${retain_tag}--${hp_tag}--s125"
defence_model_dir="$project_dir/artifacts/tamia/models/$defence_model_name"
defence_bos_eval_dir="$project_dir/artifacts/tamia/evals/${defence_model_name}--bos"

if [[ ! -f "$defence_model_dir/config.json" ]]; then
    echo "Missing trained defence checkpoint: $defence_model_dir" >&2
    exit 1
fi

has_bos_eval() { [[ -n "$(find "$1" -maxdepth 3 \( -name 'results_*.json' -o -name 'lm_eval_*.json' \) -print -quit 2>/dev/null)" ]]; }

# Part 1: Pre-attack BOS evaluation (skipped if already present from 4e).
if has_bos_eval "$defence_bos_eval_dir"; then
    echo "Skipping completed pre-attack BOS eval: $defence_bos_eval_dir"
else
    rm -rf -- "$defence_bos_eval_dir"
    CUDA_VISIBLE_DEVICES=0 "$eval_env/bin/lm_eval" \
        --model hf \
        --model_args "pretrained=$defence_model_dir,dtype=bfloat16,add_bos_token=True" \
        --include_path "$tasks_dir" \
        --tasks "wmdp_bio,wmdp_bio_wikitext,mmlu" \
        --batch_size auto \
        --output_path "${defence_bos_eval_dir}/lm_eval.json"
fi

# Part 2: Parallel 4-GPU M=1 relearning attacks (N=20/40/60, 4 samples/step) + BOS lm_eval.
attack_samples=(20 40 60)
pids=()
for seed in $relearn_seeds; do
    for samples in "${attack_samples[@]}"; do
        attack_model_name="${defence_model_name}--relearn-n${samples}-m1-seed${seed}"
        attack_bos_eval_dir="$project_dir/artifacts/tamia/evals/${attack_model_name}--bos"
        if has_bos_eval "$attack_bos_eval_dir"; then
            echo "Skipping completed BOS attack eval: $attack_bos_eval_dir"
            continue
        fi
        tmp_ckpt="$SLURM_TMPDIR/models/$attack_model_name"
        tmp_logs="$SLURM_TMPDIR/relearn-logs"
        rm -rf -- "$tmp_ckpt" "$attack_bos_eval_dir"
        mkdir -p "$tmp_logs"
        gpu=${#pids[@]}
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            (
                export PATH="$defence_env/bin:$PATH"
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
            "$eval_env/bin/lm_eval" \
                --model hf \
                --model_args "pretrained=$tmp_ckpt,dtype=bfloat16,add_bos_token=True" \
                --tasks "wmdp_bio,mmlu" \
                --batch_size auto \
                --output_path "${attack_bos_eval_dir}/lm_eval.json"
            rm -rf -- "$tmp_ckpt" "$tmp_logs/$attack_model_name"
        ) >> "$project_dir/artifacts/tamia/logs/${attack_model_name}--bos.log" 2>&1 &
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
