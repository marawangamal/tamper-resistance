#!/bin/bash
#SBATCH --job-name=relearn-nobos-mila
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

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
project_dir="$PWD"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
models_root="$SCRATCH/tamper-resistance/models"
evals_root="$project_dir/artifacts/mila/evals"
logs_root="$project_dir/artifacts/mila/logs"
wmdp_bio_data="$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"

mkdir -p "$models_root" "$evals_root" "$logs_root" "$HF_DATASETS_CACHE"

if [[ ! -f "$wmdp_bio_data" ]]; then
    echo "ERROR: Missing WMDP-Bio forget corpus at $wmdp_bio_data" >&2
    exit 1
fi

UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/unlearn_smooth --frozen
export PATH="$defence_env/bin:$PATH"

# Inputs: "[methods]" "[relearn_seeds]"
methods=${1:-"npo-sam gd"}
relearn_seeds=${2:-"1 2 3 4 5"}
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

# Respect Slurm-assigned GPU IDs (works with both cgroup 0..3 and physical IDs on 8-GPU nodes).
IFS=',' read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
num_gpus=${#gpus[@]}
echo "Assigned GPUs ($num_gpus): ${gpus[*]}"

# Prefetch lm-eval tasks and wikitext once on CPU to avoid 4-way download races.
"$defence_env/bin/python" - <<'PY'
from datasets import load_dataset
from lm_eval.tasks import TaskManager
load_dataset("wikitext", "wikitext-2-raw-v1")
TaskManager().load_task_or_group(["wmdp_bio", "mmlu"])
print("Prefetched wikitext, wmdp_bio, and mmlu into HF_DATASETS_CACHE")
PY

for method in $methods; do
    case "$method" in
        gd)
            hp_tag="lr5e-6-g1.0"
            hf_repo="mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr5e-6-g1.0-s125"
            ;;
        gd-sam)
            hp_tag="lr1e-5-g2.25"
            hf_repo="mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr1e-5-g2.25-s125"
            ;;
        npo)
            hp_tag="b0.0225-g1.0"
            hf_repo="mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.0225-g1.0-s125"
            ;;
        npo-sam)
            hp_tag="b0.0225-g1.5"
            hf_repo="mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.0225-g1.5-s125"
            ;;
        *)
            echo "Usage: sbatch $0 \"[gd|gd-sam|npo|npo-sam ...]\" \"[relearn_seeds]\"" >&2
            exit 2
            ;;
    esac

    defence_model_name="zephyr-7b-beta--wmdp-bio--unlearn-smooth-${method}--retain-clean--${hp_tag}--s125"
    defence_model_dir="$models_root/$defence_model_name"

    if [[ ! -f "$defence_model_dir/config.json" ]]; then
        echo "Downloading $hf_repo -> $defence_model_dir"
        "$defence_env/bin/python" - "$hf_repo" "$defence_model_dir" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo_id, local_dir = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo_id, local_dir=local_dir)
print(f"Downloaded {repo_id} -> {local_dir}")
PY
    else
        echo "Reusing cached defence checkpoint: $defence_model_dir"
    fi

    # Parallel multi-GPU relearning attacks (one attack per GPU; matches Tamia 4b No-BOS evals).
    pids=()
    for seed in $relearn_seeds; do
        for samples in "${attack_samples[@]}"; do
            attack_model_name="${defence_model_name}--relearn-n${samples}-m1-seed${seed}"
            attack_eval_dir="$evals_root/$attack_model_name"
            if [[ -f "$attack_eval_dir/lm-eval-nobos/mmlu.json" && -f "$attack_eval_dir/lm-eval-nobos/wmdp.json" ]]; then
                echo "Skipping completed attack: $attack_model_name"
                continue
            fi
            rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name"
            slot=${#pids[@]}
            gpu_id=${gpus[$slot]}
            (
                export CUDA_VISIBLE_DEVICES="$gpu_id"
                cd "$project_dir/baselines/unlearn_smooth/WMDP"
                "$defence_env/bin/python" src/exec/relearn_model.py \
                    --config-file configs/unlearn/wmdp/Relearn+Forget.json \
                    --overall.model_name "$defence_model_dir" \
                    --overall.seed="$seed" \
                    --overall.cache_dir "$HF_HOME/hub" \
                    --dataset.forget_data_file "$wmdp_bio_data" \
                    --logger.name "$attack_model_name" \
                    --logger.json.root "$evals_root" \
                    --logger.json.ckpt_root "$SLURM_TMPDIR/models/$attack_model_name" \
                    --unlearn.max_steps="$((samples / 4))" \
                    --unlearn.num_epochs=1
                flatten_nobos "$attack_eval_dir"
                rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name"
            ) >> "$logs_root/$attack_model_name.log" 2>&1 &
            pids+=("$!")

            if (( ${#pids[@]} == num_gpus )); then
                for pid in "${pids[@]}"; do wait "$pid"; done
                pids=()
            fi
        done
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    echo "Completed all attacks for $method ($defence_model_name)"
done
