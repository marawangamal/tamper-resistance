#!/bin/bash
#SBATCH --job-name=algn-unlearn-smooth-hpo
#SBATCH --output=artifacts/tamia/logs/run-%j.out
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

# One-time setup (run on a node with internet before sbatch; or drop *_OFFLINE / --offline if compute nodes have internet):
#   git submodule update --init baselines/unlearn_smooth
#   mkdir -p artifacts/tamia/logs "$SCRATCH/.cache/wmdp"
#   # Copy gated WMDP bio forget corpus to "$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"
#   export HF_HOME="$SCRATCH/.cache/huggingface" UV_CACHE_DIR="$SCRATCH/.cache/uv"
#   UV_PROJECT_ENVIRONMENT=/tmp/venv-us uv sync --project baselines/unlearn_smooth --frozen
#   /tmp/venv-us/bin/python -c '
#   from huggingface_hub import snapshot_download
#   from datasets import load_dataset
#   from lm_eval.tasks import TaskManager, get_task_dict
#   snapshot_download("HuggingFaceH4/zephyr-7b-beta")
#   load_dataset("wikitext", "wikitext-2-raw-v1")
#   get_task_dict(["wmdp", "mmlu"], TaskManager())
#   '
#   rm -rf /tmp/venv-us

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

# Inputs: [npo|npo-sam] [relearn_seeds]
method=${1:-npo}
relearn_seeds=${2:-"1 2 3 4"}

case "$method" in
    npo)     defence_config="configs/unlearn/wmdp/NPO.json";     defence_section="unlearn.NPO+FT";     extra_args=() ;;
    npo-sam) defence_config="configs/unlearn/wmdp/NPO+SAM.json"; defence_section="unlearn.NPO+FT+SAM"; extra_args=(--unlearn.NPO+FT+SAM.sam_rho=0.01) ;;
    *)       echo "Usage: sbatch $0 [npo|npo-sam] [relearn_seeds]" >&2; exit 2 ;;
esac

# Inter-job HP sweep (paper Appendix C ranges: beta in [0.01, 0.05], gamma in [1, 2.5]; lr=5e-6, sam_rho=0.01)
# Includes exact author winners: NPO (b=0.0225, g=1.0) and NPO+SAM (b=0.015, g=2.25).
DEFENCE_BETAS=(0.015 0.0225 0.05)
DEFENCE_GAMMAS=(1.0 1.5 2.25)

index=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
defence_beta=${DEFENCE_BETAS[index / ${#DEFENCE_GAMMAS[@]}]}
defence_gamma=${DEFENCE_GAMMAS[index % ${#DEFENCE_GAMMAS[@]}]}

# Intra-job HPO relearning attacks: N=20/40/60 samples at M=1 epoch (4 samples/step).
attack_samples=(20 40 60)

wmdp_bio_data="$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"
defence_model_name="zephyr-7b-beta--wmdp-bio--unlearn-smooth-${method}--b${defence_beta}-g${defence_gamma}--s125"
defence_model_dir="$project_dir/artifacts/tamia/models/$defence_model_name"
defence_eval_dir="$project_dir/artifacts/tamia/evals/$defence_model_name"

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
            "--${defence_section}.beta=$defence_beta" \
            "--${defence_section}.gamma=$defence_gamma" \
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
