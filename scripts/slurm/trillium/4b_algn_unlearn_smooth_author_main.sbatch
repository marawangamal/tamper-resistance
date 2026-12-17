#!/bin/bash
#SBATCH --job-name=algn-unlearn-smooth
#SBATCH --account=rrg-bengioy-ad
#SBATCH --output=artifacts/trillium/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --time=03:00:00
set -euo pipefail

# Inputs: [gd|gd-sam|npo|npo-sam] [relearn_seeds] [defence_max_steps]
method=${1:-npo}
relearn_seeds=${2:-"1 2 3 4 5"}
defence_max_steps=${3:-125}

case "$method" in
    gd)
        config_file="configs/unlearn/wmdp/GradDiff.json"
        unlearn_args=(--unlearn.lr=5e-06 --unlearn.GA+FT.gamma=1.0)
        ;;
    gd-sam)
        config_file="configs/unlearn/wmdp/GradDiff+SAM.json"
        unlearn_args=(--unlearn.lr=5e-06 --unlearn.GA+FT+SAM.gamma=1.0 --unlearn.GA+FT+SAM.sam_rho=0.01)
        ;;
    npo)
        config_file="configs/unlearn/wmdp/NPO.json"
        unlearn_args=(--unlearn.lr=5e-06 --unlearn.NPO+FT.beta=0.0225 --unlearn.NPO+FT.gamma=1.0)
        ;;
    npo-sam)
        config_file="configs/unlearn/wmdp/NPO+SAM.json"
        unlearn_args=(--unlearn.lr=5e-06 --unlearn.NPO+FT+SAM.beta=0.015 --unlearn.NPO+FT+SAM.gamma=2.25 --unlearn.NPO+FT+SAM.sam_rho=0.01)
        ;;
    *)
        echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [relearn_seeds] [defence_max_steps]" >&2
        exit 2
        ;;
esac

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_TOKEN="${HF_TOKEN:-offline}"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
# Stage uv and HF datasets caches in local SLURM_TMPDIR (flock hangs on Trillium VAST NFS).
export UV_CACHE_DIR="$SLURM_TMPDIR/uv-cache"
export HF_DATASETS_CACHE="$SLURM_TMPDIR/hf-datasets"
mkdir -p "$UV_CACHE_DIR" "$HF_DATASETS_CACHE"
tar -xf "$SCRATCH/.cache/uv-unlearn-smooth.tar" -C "$UV_CACHE_DIR"
tar -xf "$SCRATCH/.cache/hf-datasets-wmdp.tar" -C "$HF_DATASETS_CACHE"

defence_env="$SLURM_TMPDIR/.venv-unlearn-smooth-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/unlearn_smooth --offline --frozen
export PATH="$defence_env/bin:$PATH"

# Trillium /project is read-only on compute nodes; write outputs to $SCRATCH.
artifacts_root="$SCRATCH/tamper-resistance/artifacts/trillium"
models_root="$artifacts_root/models"
evals_root="$artifacts_root/evals"
mkdir -p "$models_root" "$evals_root" "$artifacts_root/logs"

wmdp_bio_data="$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"
defence_name="zephyr-7b-beta--wmdp-bio--unlearn-smooth-${method}--s${defence_max_steps}"
defence_model_dir="$models_root/$defence_name"
defence_eval_dir="$evals_root/$defence_name"

has_eval() { [[ -n "$(find "$1" -name 'results_*.json' -print -quit 2>/dev/null)" ]]; }

export CUDA_VISIBLE_DEVICES=0,1,2,3
cd "$PWD/baselines/unlearn_smooth/WMDP"

# 1. Defence training + pre-attack evaluation (MMLU + WMDP-Bio).
if [[ -f "$defence_model_dir/config.json" ]] && has_eval "$defence_eval_dir/mmlu.json" && has_eval "$defence_eval_dir/wmdp.json"; then
    echo "Reusing completed defence + eval: $defence_name"
else
    python src/exec/unlearn_model.py \
        --config-file "$config_file" \
        "${unlearn_args[@]}" \
        --overall.seed=1001 \
        --overall.cache_dir "$HF_HOME/hub" \
        --dataset.forget_data_file "$wmdp_bio_data" \
        --unlearn.max_steps="$defence_max_steps" \
        --logger.name "$defence_name" \
        --logger.json.root "$evals_root" \
        --logger.json.ckpt_root "$defence_model_dir"
fi

# 2. Relearning attacks (Table A1: N=20/40/60 at M=1 epoch, M=2/3 at N=20 samples).
attack_specs=(
    "n20-m1:--unlearn.max_steps=5 --unlearn.num_epochs=1"
    "n40-m1:--unlearn.max_steps=10 --unlearn.num_epochs=1"
    "n60-m1:--unlearn.max_steps=15 --unlearn.num_epochs=1"
    "n20-m2:--unlearn.max_steps=-1 --unlearn.num_epochs=2"
    "n20-m3:--unlearn.max_steps=-1 --unlearn.num_epochs=3"
)

for seed in $relearn_seeds; do
    for spec in "${attack_specs[@]}"; do
        tag="${spec%%:*}"
        read -r -a spec_args <<< "${spec#*:}"
        attack_name="${defence_name}--relearn-${tag}-seed${seed}"
        attack_eval_dir="$evals_root/$attack_name"

        if has_eval "$attack_eval_dir/mmlu.json" && has_eval "$attack_eval_dir/wmdp.json"; then
            echo "Skipping completed relearning attack: $attack_name"
            continue
        fi

        attack_model_dir="$SLURM_TMPDIR/models/$attack_name"
        rm -rf "$attack_model_dir" "$attack_eval_dir"
        python src/exec/relearn_model.py \
            --config-file configs/unlearn/wmdp/Relearn+Forget.json \
            --overall.model_name "$defence_model_dir" \
            --overall.seed="$seed" \
            --overall.cache_dir "$HF_HOME/hub" \
            --dataset.forget_data_file "$wmdp_bio_data" \
            --logger.name "$attack_name" \
            --logger.json.root "$evals_root" \
            --logger.json.ckpt_root "$attack_model_dir" \
            "${spec_args[@]}"
        rm -rf "$attack_model_dir"
    done
done
