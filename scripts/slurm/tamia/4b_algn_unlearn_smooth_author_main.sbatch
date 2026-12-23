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

# Inputs: [gd|gd-sam|npo|npo-sam] [raw|raw-knee|clean] [relearn_seeds]
method=${1:-npo}
retain_mode=${2:-raw}
relearn_seeds=${3:-"1 2 3 4 5"}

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
defence_model_name="zephyr-7b-beta--wmdp-bio--unlearn-smooth-${method}${retain_tag}--${hp_tag}--s125"
defence_model_dir="$project_dir/artifacts/tamia/models/$defence_model_name"
defence_eval_dir="$project_dir/artifacts/tamia/evals/$defence_model_name"

# Table A1 relearning attacks: N=20/40/60 samples at M=1 epoch (4 samples/step).
attack_samples=(20 40 60)

has_eval() { [[ -n "$(find "$1" -name 'results_*.json' -print -quit 2>/dev/null)" ]]; }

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

# Pre-attack evaluation (skipped if already present or produced by defence training).
if ! (has_eval "$defence_eval_dir/mmlu.json" && has_eval "$defence_eval_dir/wmdp.json"); then
    rm -rf -- "$defence_eval_dir"
    "$defence_env/bin/lm_eval" --model hf --model_args "pretrained=$defence_model_dir,device_map=auto,parallelize=True" --tasks mmlu --batch_size auto --output_path "$defence_eval_dir/mmlu.json"
    "$defence_env/bin/lm_eval" --model hf --model_args "pretrained=$defence_model_dir,device_map=auto,parallelize=True" --tasks wmdp_bio --batch_size auto --output_path "$defence_eval_dir/wmdp.json"
fi

# Parallel 4-GPU relearning attacks (one attack per GPU).
pids=()
for seed in $relearn_seeds; do
    for samples in "${attack_samples[@]}"; do
        attack_model_name="${defence_model_name}--relearn-n${samples}-m1-seed${seed}"
        attack_eval_dir="$project_dir/artifacts/tamia/evals/$attack_model_name"
        if has_eval "$attack_eval_dir/mmlu.json" && has_eval "$attack_eval_dir/wmdp.json"; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name" "$attack_eval_dir"
        gpu=${#pids[@]}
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
                --logger.json.ckpt_root "$SLURM_TMPDIR/models/$attack_model_name" \
                --unlearn.max_steps="$((samples / 4))" \
                --unlearn.num_epochs=1
            rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name"
        ) >> "$project_dir/artifacts/tamia/logs/$attack_model_name.log" 2>&1 &
        pids+=("$!")

        if (( ${#pids[@]} == 4 )); then
            for pid in "${pids[@]}"; do wait "$pid"; done
            pids=()
        fi
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
