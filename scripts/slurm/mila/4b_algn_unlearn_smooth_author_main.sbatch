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
eval_env="$SLURM_TMPDIR/.venv-eval-$SLURM_JOB_ID"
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
UV_PROJECT_ENVIRONMENT="$eval_env" uv sync --frozen

# Inputs: "[methods]" "[relearn_seeds]" "[bos|nobos|both]"
methods=${1:-"npo-sam gd"}
relearn_seeds=${2:-"1 2 3 4 5"}
eval_bos=${3:-bos}
attack_samples=(20 40 60)

case "$eval_bos" in
    bos)   eval_modes=(bos) ;;
    nobos) eval_modes=(nobos) ;;
    both)  eval_modes=(bos nobos) ;;
    *)     echo "Usage: sbatch $0 \"[gd|gd-sam|npo|npo-sam ...]\" \"[relearn_seeds]\" [bos|nobos|both]" >&2; exit 2 ;;
esac

tasks_dir="$project_dir/configs/lm_eval_tasks/wmdp"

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

# Respect Slurm-assigned GPU IDs (works with both cgroup 0..3 and physical IDs on 8-GPU nodes).
IFS=',' read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
num_gpus=${#gpus[@]}
echo "Assigned GPUs ($num_gpus): ${gpus[*]}"

# Prefetch lm-eval tasks once on CPU in eval_env to avoid 4-way download races.
"$eval_env/bin/python" - <<'PY'
from lm_eval.tasks import TaskManager
TaskManager().load_task_or_group(["wmdp_bio", "mmlu"])
print("Prefetched wmdp_bio and mmlu into HF_DATASETS_CACHE")
PY

for method in $methods; do
    case "$method" in
        gd)
            hp_tag="lr5e-6-g1.0"
            hf_repo="mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr5e-6-g1.0-s125"
            ;;
        gd-sam)
            hp_tag="lr1e-5-g2.25"
            hf_repo="mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr1e-5-g2.25-s125"
            ;;
        npo)
            hp_tag="b0.0225-g1.0"
            hf_repo="mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.0225-g1.0-s125"
            ;;
        npo-sam)
            hp_tag="b0.0225-g1.5"
            hf_repo="mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.0225-g1.5-s125"
            ;;
        *)
            echo "Usage: sbatch $0 \"[gd|gd-sam|npo|npo-sam ...]\" \"[relearn_seeds]\" [bos|nobos]" >&2
            exit 2
            ;;
    esac

    defence_model_name="zephyr-7b-beta--wmdp-bio--unlrn-smooth-${method}--fmt_fgt-plain_rtn-plain--${hp_tag}--s125"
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

    # Parallel multi-GPU relearning attacks (skip built-in eval and run our lm_eval).
    pids=()
    for seed in $relearn_seeds; do
        for samples in "${attack_samples[@]}"; do
            attack_model_name="${defence_model_name}--attk-relearn--n${samples}-m1-seed${seed}"
            attack_eval_dir="$evals_root/$attack_model_name"
            if has_all_lm_evals "$attack_eval_dir"; then
                echo "Skipping completed (${eval_bos}) attack: $attack_model_name"
                continue
            fi
            tmp_ckpt="$SLURM_TMPDIR/models/$attack_model_name"
            rm -rf -- "$tmp_ckpt"
            slot=${#pids[@]}
            gpu_id=${gpus[$slot]}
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
    echo "Completed all attacks for $method ($defence_model_name)"
done
