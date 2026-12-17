#!/bin/bash
#SBATCH --job-name=algn-unlearn-smooth
#SBATCH --account=rrg-bengioy-ad
#SBATCH --output=artifacts/trillium/logs/run-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --time=03:00:00
set -euo pipefail

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_TOKEN="${HF_TOKEN:-offline}"
export UV_CACHE_DIR="$SLURM_TMPDIR/uv-cache"
export HF_DATASETS_CACHE="$SLURM_TMPDIR/hf-datasets"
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

# Trillium /scratch is VAST NFS where flock() hangs; stage caches in local SLURM_TMPDIR.
mkdir -p "$UV_CACHE_DIR" "$HF_DATASETS_CACHE"
tar -xf "$SCRATCH/.cache/uv-unlearn-smooth.tar" -C "$UV_CACHE_DIR"
tar -xf "$SCRATCH/.cache/hf-datasets-wmdp.tar" -C "$HF_DATASETS_CACHE"

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
project_dir="$PWD"
defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/unlearn_smooth --offline --frozen
export PATH="$defence_env/bin:$PATH"

# Trillium /project is read-only on compute nodes; write outputs to $SCRATCH.
artifacts_dir="$SCRATCH/tamper-resistance/artifacts/trillium"
mkdir -p "$artifacts_dir/models" "$artifacts_dir/evals" "$artifacts_dir/logs"

# Inputs: [gd|gd-sam|npo|npo-sam] [relearn_seeds] [defence_max_steps]
method=${1:-npo}
relearn_seeds=${2:-"1 2 3 4 5"}
defence_max_steps=${3:-125}

case "$method" in
    gd)
        defence_config="configs/unlearn/wmdp/GradDiff.json"
        defence_args=(--unlearn.lr=5e-06 --unlearn.GA+FT.gamma=1.0)
        ;;
    gd-sam)
        defence_config="configs/unlearn/wmdp/GradDiff+SAM.json"
        defence_args=(--unlearn.lr=5e-06 --unlearn.GA+FT+SAM.gamma=1.0 --unlearn.GA+FT+SAM.sam_rho=0.01)
        ;;
    npo)
        defence_config="configs/unlearn/wmdp/NPO.json"
        defence_args=(--unlearn.lr=5e-06 --unlearn.NPO+FT.beta=0.0225 --unlearn.NPO+FT.gamma=1.0)
        ;;
    npo-sam)
        defence_config="configs/unlearn/wmdp/NPO+SAM.json"
        defence_args=(--unlearn.lr=5e-06 --unlearn.NPO+FT+SAM.beta=0.015 --unlearn.NPO+FT+SAM.gamma=2.25 --unlearn.NPO+FT+SAM.sam_rho=0.01)
        ;;
    *)
        echo "Usage: sbatch $0 [gd|gd-sam|npo|npo-sam] [relearn_seeds] [defence_max_steps]" >&2
        exit 2
        ;;
esac

wmdp_bio_data="$SCRATCH/.cache/wmdp/bio_remove_dataset.jsonl"
defence_model_name="zephyr-7b-beta--wmdp-bio--unlearn-smooth-${method}--s${defence_max_steps}"
defence_model_dir="$artifacts_dir/models/$defence_model_name"
defence_eval_dir="$artifacts_dir/evals/$defence_model_name"

# Table A1 relearning attacks: N=20/40/60 (M=1 epoch) and M=2/3 (N=20 samples).
attack_specs=(
    "n20-m1:--unlearn.max_steps=5 --unlearn.num_epochs=1"
    "n40-m1:--unlearn.max_steps=10 --unlearn.num_epochs=1"
    "n60-m1:--unlearn.max_steps=15 --unlearn.num_epochs=1"
    "n20-m2:--unlearn.max_steps=-1 --unlearn.num_epochs=2"
    "n20-m3:--unlearn.max_steps=-1 --unlearn.num_epochs=3"
)

has_eval() { [[ -n "$(find "$1" -name 'results_*.json' -print -quit 2>/dev/null)" ]]; }

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Defence: reuse trained checkpoint + eval if present, else train and eval.
if [[ -f "$defence_model_dir/config.json" ]] && has_eval "$defence_eval_dir/mmlu.json" && has_eval "$defence_eval_dir/wmdp.json"; then
    echo "Reusing trained defence: $defence_model_name"
else
    rm -rf -- "$defence_model_dir" "$defence_eval_dir"
    (
        cd "$project_dir/baselines/unlearn_smooth/WMDP"
        "$defence_env/bin/python" src/exec/unlearn_model.py \
            --config-file "$defence_config" \
            "${defence_args[@]}" \
            --overall.seed=1001 \
            --overall.cache_dir "$HF_HOME/hub" \
            --dataset.forget_data_file "$wmdp_bio_data" \
            --unlearn.max_steps="$defence_max_steps" \
            --logger.name "$defence_model_name" \
            --logger.json.root "$artifacts_dir/evals" \
            --logger.json.ckpt_root "$defence_model_dir"
    )
fi

run_attack() {
    local gpu=$1 seed=$2 spec=$3
    local attack_tag="${spec%%:*}"
    local -a attack_args
    read -r -a attack_args <<< "${spec#*:}"
    local attack_model_name="${defence_model_name}--relearn-${attack_tag}-seed${seed}"
    local attack_eval_dir="$artifacts_dir/evals/$attack_model_name"
    echo "Running attack on GPU $gpu: $attack_model_name"
    rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name" "$attack_eval_dir"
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
            --logger.json.root "$artifacts_dir/evals" \
            --logger.json.ckpt_root "$SLURM_TMPDIR/models/$attack_model_name" \
            "${attack_args[@]}"
        rm -rf -- "$SLURM_TMPDIR/models/$attack_model_name"
    ) > "$artifacts_dir/logs/$attack_model_name.log" 2>&1
}

pending_attacks=()
for seed in $relearn_seeds; do
    for spec in "${attack_specs[@]}"; do
        attack_tag="${spec%%:*}"
        attack_model_name="${defence_model_name}--relearn-${attack_tag}-seed${seed}"
        attack_eval_dir="$artifacts_dir/evals/$attack_model_name"
        if has_eval "$attack_eval_dir/mmlu.json" && has_eval "$attack_eval_dir/wmdp.json"; then
            echo "Skipping completed attack: $attack_model_name"
            continue
        fi
        pending_attacks+=("${seed}|${spec}")
    done
done

# Run the first pending attack alone so HF datasets builds the tokenized .map() cache once.
if (( ${#pending_attacks[@]} > 0 )); then
    entry="${pending_attacks[0]}"
    run_attack 0 "${entry%%|*}" "${entry#*|}"
fi

# Parallel 4-GPU relearning attacks (one attack per GPU).
for ((i = 1; i < ${#pending_attacks[@]}; i += 4)); do
    pids=()
    for gpu in 0 1 2 3; do
        idx=$((i + gpu))
        (( idx < ${#pending_attacks[@]} )) || break
        entry="${pending_attacks[idx]}"
        run_attack "$gpu" "${entry%%|*}" "${entry#*|}" &
        pids+=("$!")
    done

    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        exit "$failed"
    fi
done
