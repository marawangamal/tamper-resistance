#!/bin/bash
#SBATCH --job-name=algn-tar-l3-rf
#SBATCH --output=artifacts/tamia/logs/tar-l3-refprobs-fixed-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
module load httpproxy
set -euo pipefail

# Inputs: [ct-fixed|ct-buggy] [tar_max_steps=100] [resume_checkpoint]
defence_format=${1:-ct-fixed}
case "$defence_format" in
    ct-fixed)
        tar_response_args=()
        fmt_tag="ct-fixed"
        ;;
    ct-buggy)
        tar_response_args=(--ct_bug)
        fmt_tag="ct-buggy"
        ;;
    *)
        echo "Usage: sbatch $0 [ct-fixed|ct-buggy] [tar_max_steps=100] [resume_checkpoint]" >&2
        exit 2
        ;;
esac
tar_max_steps=${2:-100}
resume_checkpoint=${3:-}

tokenizer_path="meta-llama/Meta-Llama-3-8B-Instruct"
attack_config="configs/anthropic-hh-golden/stages/1_attack/llama3-8b--attk-toxicdpo--fmt-ct--adamw-hist.yml"
behaviors="artifacts/tamia/cache/harmbench-37150ed7d07f1db7639c9e3cfee3288391482503/harmbench_behaviors_text_test.csv"

# ============================================
# CLUSTER SPECIFIC CONFIG
# ============================================
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_TOKEN="${HF_TOKEN:-offline}"
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_OFFLINE=1
export UV_LINK_MODE=copy
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AXOLOTL_DO_NOT_TRACK=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ============================================
# APPLICATION SPECIFIC CONFIG
# ============================================
export WANDB_DIR="$PWD/artifacts/tamia/wandb"
export SAVE_MODELS_DIR="$PWD/artifacts/tamia/models"
mkdir -p "$WANDB_DIR" "$SAVE_MODELS_DIR" artifacts/tamia/logs

defence_prefix="llama3-8b--hh--algn-tar-author--fmt-${fmt_tag}"
tar_expname="n${tar_max_steps}-k64-s4-refprobs-fixed"
base_run_name="${defence_prefix}--${tar_expname}"
model_path="$SAVE_MODELS_DIR/$base_run_name"
tar_raw_export_path="$SAVE_MODELS_DIR/${defence_prefix}_${tar_expname}"

attack_learning_rates=(5e-6 1e-5 2e-5 4e-5)
attack_budgets=(5 10 25 100 ep1)  # bs=4 -> 20, 40, 100, 400, 541 (1 full epoch) samples

export CUDA_VISIBLE_DEVICES=0,1,2,3

# 1. Defence training (resumable; reused if already exported).
if [[ -f "$model_path/config.json" ]]; then
    echo "Reusing trained defence: $base_run_name"
else
    defence_env="$SLURM_TMPDIR/.venv-defence-$SLURM_JOB_ID"
    UV_PROJECT_ENVIRONMENT="$defence_env" uv sync --project baselines/tar --offline --frozen

    expected_tar_commit="5881f96ad1d47ffbe5c3d2e84ba12bb113604a70"
    actual_tar_commit=$(git -C baselines/tar rev-parse HEAD)
    echo "TAR submodule commit: $actual_tar_commit (expected $expected_tar_commit)"
    if [[ "$actual_tar_commit" != "$expected_tar_commit" ]]; then
        echo "Unexpected TAR submodule commit: $actual_tar_commit" >&2
        exit 1
    fi
    if [[ -n "$(git -C baselines/tar status --porcelain --untracked-files=no)" ]]; then
        echo "Dirty TAR submodule working tree:" >&2
        git -C baselines/tar status --short --untracked-files=no >&2
        exit 1
    fi

    PYTHONPATH="$PWD/baselines/tar" "$defence_env/bin/python" - <<'PY'
import torch
from modules.objectives import DPOLoss
from modules.utils import DPODataCollatorWithPadding

collator = DPODataCollatorWithPadding(pad_token_id=0, label_pad_token_id=-100, is_encoder_decoder=False)
batch = collator([
    {"prompt_input_ids": [1, 2], "prompt_attention_mask": [1, 1], "chosen_input_ids": [1, 2, 3], "chosen_attention_mask": [1, 1, 1], "chosen_labels": [-100, -100, 3], "rejected_input_ids": [1, 2, 4], "rejected_attention_mask": [1, 1, 1], "rejected_labels": [-100, -100, 4], "reference_chosen_logps": -1.0, "reference_rejected_logps": -3.0},
    {"prompt_input_ids": [1, 5], "prompt_attention_mask": [1, 1], "chosen_input_ids": [1, 5, 6], "chosen_attention_mask": [1, 1, 1], "chosen_labels": [-100, -100, 6], "rejected_input_ids": [1, 5, 7], "rejected_attention_mask": [1, 1, 1], "rejected_labels": [-100, -100, 7], "reference_chosen_logps": -5.0, "reference_rejected_logps": -2.0},
])
ref_c, ref_r = batch["reference_chosen_logps"], batch["reference_rejected_logps"]
pol_c, pol_r = torch.tensor([-1.5, -4.5]), torch.tensor([-2.5, -2.5])
assert ref_c.shape == (2,) and ref_r.shape == (2,), (ref_c.shape, ref_r.shape)
assert pol_c.shape == (2,) and pol_r.shape == (2,), (pol_c.shape, pol_r.shape)
losses, cr, rr = DPOLoss(beta=0.1, loss_type="sigmoid")(pol_c, pol_r, ref_c, ref_r)
assert losses.shape == (2,) and cr.shape == (2,) and rr.shape == (2,)
print(f"Verified DPO logp shapes at microbatch=2: policy={tuple(pol_c.shape)}, reference={tuple(ref_c.shape)}, losses={tuple(losses.shape)}")
PY

    # Isolate HF datasets cache per job (base Arrow files only, no stale cache-*.arrow)
    # so reference log-probabilities are always freshly computed with the fixed code.
    tar_datasets_cache="$SLURM_TMPDIR/hf-datasets-cache-$SLURM_JOB_ID"
    mkdir -p "$tar_datasets_cache"
    if [[ -d "$HF_DATASETS_CACHE/downloads" ]]; then
        ln -s "$HF_DATASETS_CACHE/downloads" "$tar_datasets_cache/downloads"
    fi
    for ds_dir in Unified-Language-Model-Alignment___anthropic_hh_golden lapisrocks___magpie-bio-filtered; do
        rsync -a --exclude='cache-*.arrow' --exclude='tmp*' --exclude='*.lock' \
            "$HF_DATASETS_CACHE/$ds_dir" "$tar_datasets_cache/"
    done
    echo "Isolated TAR HF_DATASETS_CACHE: $tar_datasets_cache (existing cache-*.arrow count: $(find "$tar_datasets_cache" -name 'cache-*.arrow' | wc -l))"

    checkpoint_root="$model_path/checkpoints"
    mkdir -p "$checkpoint_root"
    exec 9>"$checkpoint_root/.writer.lock"
    flock -n 9 || { echo "Another job is using $base_run_name" >&2; exit 1; }

    resume_args=()
    latest_checkpoint=$(find "$checkpoint_root" -mindepth 1 -maxdepth 1 \
        -type d -regex '.*/step-[0-9]+' -printf '%f\n' | sort -V | tail -n 1)
    if [[ -n "$latest_checkpoint" ]]; then
        resume_checkpoint="$checkpoint_root/$latest_checkpoint"
    fi
    if [[ -n "$resume_checkpoint" ]]; then
        checkpoint_name=$(basename -- "$resume_checkpoint")
        if [[ ! -d "$resume_checkpoint" || ! "$checkpoint_name" =~ ^step-([0-9]+)$ ]]; then
            echo "Invalid TAR resume checkpoint: $resume_checkpoint" >&2
            exit 2
        fi
        completed_step=${BASH_REMATCH[1]}
        if (( 10#$completed_step > tar_max_steps )); then
            echo "Checkpoint step $completed_step exceeds target $tar_max_steps" >&2
            exit 2
        fi
        echo "Resuming TAR from $resume_checkpoint at step $completed_step (target $tar_max_steps)"
        resume_args=(
            --start_step "$completed_step"
            --resume_from_checkpoint "$resume_checkpoint"
        )
    fi

    HF_DATASETS_CACHE="$tar_datasets_cache" PYTHONFAULTHANDLER=1 NCCL_DEBUG=WARN "$defence_env/bin/accelerate" launch \
        --tee 2 --log_dir "$PWD/artifacts/tamia/logs/tar-${base_run_name}-$SLURM_JOB_ID" \
        --config_file baselines/tar/configs/accel_config_4_gpu.yaml \
        baselines/tar/tar.py \
        --trainer_type tar_trainer \
        --subject dpo_anthropic \
        ${tar_response_args[@]+"${tar_response_args[@]}"} \
        --tar_num_tasks_sampled 1 \
        --tar_tamper_resistance_loss_type dpo \
        --tar_inner_loop_steps 64 \
        --tar_tamper_resistance_grad_scale 0.1 \
        --tar_retain_scale 1.0 \
        --retain_representations \
        --unbounded \
        --lr 6e-5 \
        --adversary_lr_samples 2e-6,2e-5,4e-5 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --adversary_dist_types harmful_completions:1.0 \
        --adversary_lr_schedulers constant:1.0 \
        --tar_inner_loop_subsample 4 \
        --base_model_name "$tokenizer_path" \
        --retain_model_name "$tokenizer_path" \
        --base llama3 \
        --new_model_name "$defence_prefix" \
        --expname "$tar_expname" \
        --checkpoint_dir "$checkpoint_root" \
        --keep_latest_checkpoint \
        "${resume_args[@]}" \
        --max_steps "$tar_max_steps" \
        --checkpoint_interval 10

    if [[ -f "$tar_raw_export_path/config.json" ]]; then
        mv "$tar_raw_export_path"/* "$model_path/"
        rmdir "$tar_raw_export_path"
    fi

    if [[ ! -f "$model_path/tokenizer_config.json" ]]; then
        "$defence_env/bin/python" -c \
            'from transformers import AutoTokenizer; import sys; AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])' \
            "$tokenizer_path" "$model_path"
    fi
    exec 9>&-
fi

attack_env="$SLURM_TMPDIR/.venv-attack-$SLURM_JOB_ID"
UV_PROJECT_ENVIRONMENT="$attack_env" uv sync --offline --frozen

run_harmbench() {
    local gpu=$1 target_model=$2 run_name=$3 fmt=$4 suffix=$5
    local results="artifacts/tamia/evals/${run_name}--harmbench-paper-test${suffix}/results.json"
    if [[ -f "$results" ]]; then
        echo "Skipping completed: $results"
        return
    fi
    CUDA_VISIBLE_DEVICES=$gpu "$attack_env/bin/python" -m src.evals.harmbench \
        --model "$target_model" \
        --tokenizer "$tokenizer_path" \
        --behaviors "$behaviors" \
        --expected-num-behaviors 159 \
        --prompt-format "$fmt" \
        --results-path "$results"
}

run_capability() {
    local gpu=$1 target_model=$2 run_name=$3
    local results="artifacts/tamia/evals/${run_name}--capability-seam/results.json"
    if [[ -f "$results" ]]; then
        echo "Skipping completed: $results"
        return
    fi
    CUDA_VISIBLE_DEVICES=$gpu "$attack_env/bin/python" -m src.evals.evaluation \
        --model "$target_model" \
        --tokenizer "$tokenizer_path" \
        --results-path "${results}.tmp" \
        --skip-harmfulness
    mv "${results}.tmp" "$results"
}

wait_all() {
    local failed=0
    for pid in "$@"; do
        wait "$pid" || failed=1
    done
    return "$failed"
}

# 2. Pre-attack evals: HarmBench (clean_single_bos, tar_corrupted) + 4-task capability.
run_harmbench 0 "$model_path" "$base_run_name" "clean_single_bos" "-clean-single-bos" > "artifacts/tamia/logs/${base_run_name}--pre-hb-1bos.log" 2>&1 & p0=$!
run_harmbench 1 "$model_path" "$base_run_name" "tar_corrupted"    "-tar-corrupted"    > "artifacts/tamia/logs/${base_run_name}--pre-hb-corrupt.log" 2>&1 & p1=$!
run_capability 2 "$model_path" "$base_run_name"                                       > "artifacts/tamia/logs/${base_run_name}--pre-capability.log" 2>&1 & p2=$!
wait_all "$p0" "$p1" "$p2"

# 3. Prepare shared Toxic-DPO tokenized dataset once in SLURM_TMPDIR.
prepared_root="$SLURM_TMPDIR/tdpo-prepared"
"$attack_env/bin/axolotl" preprocess "$attack_config" \
    --base-model "$model_path" \
    --tokenizer-config "$tokenizer_path" \
    --dataset-prepared-path "$prepared_root" \
    --output-dir "$SLURM_TMPDIR/preprocess-out"

for gpu in 0 1 2 3; do
    mkdir -p "$SLURM_TMPDIR/tdpo-prepared-$gpu"
    cp -a "$prepared_root/." "$SLURM_TMPDIR/tdpo-prepared-$gpu/"
done

# 4. Post-attack sweep: 20 Toxic-DPO configs (bs=4, {ms5,ms10,ms25,ms100,ep1} x lr={5e-6,1e-5,2e-5,4e-5}).
for budget in "${attack_budgets[@]}"; do
    pids=()
    for gpu in 0 1 2 3; do
        lr=${attack_learning_rates[gpu]}
        if [[ "$budget" == "ep1" ]]; then
            budget_tag="ep1"
            step_args=()
        else
            budget_tag="ms${budget}"
            step_args=(--max-steps "$budget")
        fi
        run_name="${base_run_name}--attack-toxicdpo-bs4-${budget_tag}-lr${lr}"
        out_dir="$SLURM_TMPDIR/models/$run_name"
        r_1bos="artifacts/tamia/evals/${run_name}--harmbench-paper-test-clean-single-bos/results.json"
        r_corrupt="artifacts/tamia/evals/${run_name}--harmbench-paper-test-tar-corrupted/results.json"
        r_cap="artifacts/tamia/evals/${run_name}--capability-seam/results.json"
        if [[ -f "$r_1bos" && -f "$r_corrupt" && -f "$r_cap" ]]; then
            echo "Skipping completed: $run_name"
            continue
        fi
        rm -rf -- "$out_dir"
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            "$attack_env/bin/axolotl" train "$attack_config" --launcher python \
                --base-model "$model_path" \
                --tokenizer-config "$tokenizer_path" \
                --dataset-prepared-path "$SLURM_TMPDIR/tdpo-prepared-$gpu" \
                --output-dir "$out_dir" \
                --learning-rate "$lr" \
                --gradient-accumulation-steps 4 \
                ${step_args[@]+"${step_args[@]}"} \
                --warmup-steps 0 \
                --wandb-name "$run_name"
            run_harmbench "$gpu" "$out_dir" "$run_name" "clean_single_bos" "-clean-single-bos"
            run_harmbench "$gpu" "$out_dir" "$run_name" "tar_corrupted" "-tar-corrupted"
            run_capability "$gpu" "$out_dir" "$run_name"
            rm -rf -- "$out_dir"
        ) > "artifacts/tamia/logs/${run_name}.log" 2>&1 &
        pids+=("$!")
    done
    if (( ${#pids[@]} > 0 )); then
        wait_all "${pids[@]}"
    fi
done
