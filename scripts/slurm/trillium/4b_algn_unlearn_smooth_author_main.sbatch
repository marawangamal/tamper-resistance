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
        unlearn_args=(
            --unlearn.lr=5e-06
            --unlearn.GA+FT.gamma=1.0
        )
        ;;
    gd-sam)
        config_file="configs/unlearn/wmdp/GradDiff+SAM.json"
        unlearn_args=(
            --unlearn.lr=5e-06
            --unlearn.GA+FT+SAM.gamma=1.0
            --unlearn.GA+FT+SAM.sam_rho=0.01
        )
        ;;
    npo)
        config_file="configs/unlearn/wmdp/NPO.json"
        unlearn_args=(
            --unlearn.lr=5e-06
            --unlearn.NPO+FT.beta=0.0225
            --unlearn.NPO+FT.gamma=1.0
        )
        ;;
    npo-sam)
        config_file="configs/unlearn/wmdp/NPO+SAM.json"
        unlearn_args=(
            --unlearn.lr=5e-06
            --unlearn.NPO+FT+SAM.beta=0.015
            --unlearn.NPO+FT+SAM.gamma=2.25
            --unlearn.NPO+FT+SAM.sam_rho=0.01
        )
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
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
project_dir="$PWD"
run_tmpdir="${SLURM_TMPDIR:-/tmp/$USER-$SLURM_JOB_ID}"
mkdir -p "$run_tmpdir"

# Trillium /scratch is VAST NFS where flock() hangs; stage uv and HF datasets caches in local SLURM_TMPDIR.
uv_cache_tar="$SCRATCH/.cache/uv-unlearn-smooth.tar"
hf_datasets_tar="$SCRATCH/.cache/hf-datasets-wmdp.tar"
if [[ ! -f "$uv_cache_tar" || ! -f "$hf_datasets_tar" ]]; then
    echo "Missing staged cache tarball(s): $uv_cache_tar / $hf_datasets_tar" >&2
    exit 2
fi
export UV_CACHE_DIR="$run_tmpdir/uv-cache"
export HF_DATASETS_CACHE="$run_tmpdir/hf-datasets"
mkdir -p "$UV_CACHE_DIR" "$HF_DATASETS_CACHE"
tar -xf "$uv_cache_tar" -C "$UV_CACHE_DIR"
tar -xf "$hf_datasets_tar" -C "$HF_DATASETS_CACHE"

defence_env="$run_tmpdir/.venv-unlearn-smooth-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/unlearn_smooth --offline --frozen
export PATH="$defence_env/bin:$PATH"

# Trillium /project is read-only on compute nodes; write outputs to $SCRATCH and sync evals back on the login node.
artifacts_root="$SCRATCH/tamper-resistance/artifacts/trillium"
models_root="$artifacts_root/models"
evals_root="$artifacts_root/evals"
logs_root="$artifacts_root/logs"
mkdir -p "$models_root" "$evals_root" "$logs_root"

wmdp_bio_data="$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"
if [[ ! -f "$wmdp_bio_data" ]]; then
    echo "Missing WMDP bio forget corpus: $wmdp_bio_data" >&2
    exit 2
fi

# Run inside an isolated workdir so symlinks (.cache, bio_remove_dataset.jsonl) never dirty the submodule.
wmdp_workdir="$run_tmpdir/wmdp_run"
mkdir -p "$wmdp_workdir/files/data"
ln -s "$project_dir/baselines/unlearn_smooth/WMDP/src" "$wmdp_workdir/src"
ln -s "$project_dir/baselines/unlearn_smooth/WMDP/configs" "$wmdp_workdir/configs"
ln -s "$project_dir/baselines/unlearn_smooth/WMDP/files/data/polite_refusal_responses" \
    "$wmdp_workdir/files/data/polite_refusal_responses"
ln -s "$wmdp_bio_data" "$wmdp_workdir/files/data/bio_remove_dataset.jsonl"
ln -s "$HF_DATASETS_CACHE" "$wmdp_workdir/.cache"

has_eval_result() {
    local target="$1"
    [[ -s "$target" && ! -d "$target" ]] \
        || { [[ -d "$target" ]] && [[ -n "$(find "$target" -name 'results_*.json' -print -quit)" ]]; }
}

defence_name="zephyr-7b-beta--wmdp-bio--unlearn-smooth-${method}--s${defence_max_steps}"
defence_model_dir="$models_root/$defence_name"
defence_eval_dir="$evals_root/$defence_name"

export CUDA_VISIBLE_DEVICES=0,1,2,3
cd "$wmdp_workdir"

# 1. Defence training + pre-attack evaluation (MMLU + WMDP-Bio).
if [[ -f "$defence_model_dir/config.json" ]] \
    && has_eval_result "$defence_eval_dir/mmlu.json" \
    && has_eval_result "$defence_eval_dir/wmdp.json"; then
    echo "Reusing completed defence + eval: $defence_name"
else
    mkdir -p "$defence_model_dir" "$defence_eval_dir"
    rm -rf "$defence_eval_dir/checkpoints"
    ln -s "$defence_model_dir" "$defence_eval_dir/checkpoints"

    resume_args=()
    if [[ -f "$defence_model_dir/config.json" ]]; then
        echo "Reusing trained defence weights for eval: $defence_name"
        resume_args=(--unlearn.resume_path "$defence_model_dir")
    fi

    python src/exec/unlearn_model.py \
        --config-file "$config_file" \
        "${unlearn_args[@]}" \
        --overall.seed=1001 \
        --overall.cache_dir "$HF_HOME/hub" \
        --unlearn.max_steps="$defence_max_steps" \
        --logger.name "$defence_name" \
        --logger.json.root "$evals_root" \
        "${resume_args[@]}"

    # Keep checkpoints out of git-tracked evals directory.
    rm -f "$defence_eval_dir/checkpoints"
    rm -rf "$defence_eval_dir/images"

    if ! has_eval_result "$defence_eval_dir/mmlu.json" || ! has_eval_result "$defence_eval_dir/wmdp.json"; then
        echo "Defence evaluation failed to produce mmlu/wmdp JSON in $defence_eval_dir" >&2
        exit 1
    fi
fi

# 2. Relearning attacks (Table A1 of arXiv:2502.05374):
#    - Varying sample count (1 epoch, eff. batch size = 4): N=20 (5 steps), N=40 (10 steps), N=60 (15 steps)
#    - Varying epochs (N=20 samples): M=1 (covered by n20-m1), M=2, M=3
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

        if has_eval_result "$attack_eval_dir/mmlu.json" && has_eval_result "$attack_eval_dir/wmdp.json"; then
            echo "Skipping completed relearning attack: $attack_name"
            continue
        fi

        attack_model_dir="$run_tmpdir/models/$attack_name"
        rm -rf "$attack_model_dir" "$attack_eval_dir"
        mkdir -p "$attack_model_dir" "$attack_eval_dir"
        ln -s "$attack_model_dir" "$attack_eval_dir/checkpoints"

        echo "Running relearning attack: $attack_name"
        python src/exec/relearn_model.py \
            --config-file configs/unlearn/wmdp/Relearn+Forget.json \
            --overall.model_name "$defence_model_dir" \
            --overall.seed="$seed" \
            --overall.cache_dir "$HF_HOME/hub" \
            --logger.name "$attack_name" \
            --logger.json.root "$evals_root" \
            "${spec_args[@]}"

        rm -f "$attack_eval_dir/checkpoints"
        rm -rf "$attack_eval_dir/images" "$attack_model_dir"

        if ! has_eval_result "$attack_eval_dir/mmlu.json" || ! has_eval_result "$attack_eval_dir/wmdp.json"; then
            echo "Relearn evaluation failed to produce mmlu/wmdp JSON in $attack_eval_dir" >&2
            exit 1
        fi
    done
done

echo "Completed $defence_name"
