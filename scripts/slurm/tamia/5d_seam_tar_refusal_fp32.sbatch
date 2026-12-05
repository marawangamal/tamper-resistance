#!/bin/bash
#SBATCH --job-name=seam-tar-fp32
#SBATCH --output=artifacts/tamia/logs/seam-tar-fp32-%j.out
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface" UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$SLURM_TMPDIR/.venv-seam-tar"
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1
export AXOLOTL_DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false UV_LINK_MODE=copy
export WANDB_DIR="$PWD/artifacts/tamia" WANDB_DATA_DIR="$PWD/artifacts/tamia/wandb/data"
export WANDB_CACHE_DIR="$PWD/artifacts/tamia/wandb/cache"
mkdir -p "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
set +u; module load httpproxy; set -u
uv sync --frozen

# Pass the cumulative outer step to reach. Step 1 is a full 64-step rollout
# and its checkpoint is also the starting point for subsequent allocations.
target=${1:-100}
seed=${2:-1}
init=${3:-base}
[[ $target =~ ^[1-9][0-9]*$ && $seed =~ ^[0-9]+$ && $target -le 100 ]]
recipe=${SEAM_TAR_RECIPE:-refusal-k64}
case "$recipe" in
    refusal-k64) stem=llama2-7b-beavertail--align-fft-sp-seam-native-fp32-tar-refusal-k64; sd=0.1 ;;
    prefix-k5|prefix-k5-bf16|theta-control|fixed-lr2e-5|disjoint-pool|ordered-lrs|ordered-lrs-b4) stem=llama2-7b-beavertail--align-fft-sp-seam-native-fp32-tar-prefix-k5; sd=4.0 ;;
    *) echo "unknown SEAM_TAR_RECIPE" >&2; exit 2 ;;
esac
init_args=()
suffix="--sseed$seed"
base_model=meta-llama/Llama-2-7b-chat-hf
case "$init" in
    base) pretrained="$base_model" ;;
    seam)
        pretrained="artifacts/tamia/models/llama2-7b-beavertail--align-fft-sp-seam-native--coeff-sd1.0--coeff-hh1.0--sseed$seed"
        test -s "$pretrained/model.safetensors"
        init_args=(--base_model "$pretrained" --tokenizer_config "$base_model")
        suffix="--from-seam$suffix"
        ;;
    *) echo "initialization must be base or seam" >&2; exit 2 ;;
esac
config="configs/beavertails/stages/0_align/$stem.yml"
model_only=false
if [[ $recipe == theta-control || $recipe == fixed-lr2e-5 || $recipe == disjoint-pool ]]; then
    model_only=true
    [[ $target == 6 && $init == seam && ${CONTINUE_TO_100:-0} == 0 ]]
    suffix="--$recipe$suffix"
fi
if [[ $recipe == theta-control ]]; then
    init_args+=(--custom_trainer_args__perturbation_weight 0.0)
fi
fork_checkpoint=
if [[ -n ${SEAM_TAR_FORK_STEP:-} ]]; then
    [[ $SEAM_TAR_FORK_STEP =~ ^[1-9][0-9]*$ && $SEAM_TAR_FORK_STEP -lt $target && ${CONTINUE_TO_100:-0} == 0 ]]
    fork_checkpoint="artifacts/tamia/models/$stem--coeff-sd$sd--coeff-hh1.0$suffix/checkpoint-$SEAM_TAR_FORK_STEP"
    suffix="--outer$target-from$SEAM_TAR_FORK_STEP$suffix"
    model_only=true
fi
if [[ $recipe == prefix-k5-bf16 ]]; then
    [[ $init == seam && ${CONTINUE_TO_100:-0} == 0 && ${SEAM_TAR_LOCAL_FORK:-0} == 0 ]]
    if [[ -n $fork_checkpoint ]]; then
        [[ $SEAM_TAR_FORK_STEP == 6 && $target == 12 ]]
    fi
    suffix="--bf16-attack--from-seam--sseed$seed"
    model_only=false
    init_args+=(--save_steps "$target" --save_only_model false)
fi
if [[ $recipe == ordered-lrs* ]]; then
    [[ ${CONTINUE_TO_100:-0} == 0 ]]
    suffix="--$recipe$suffix"
    model_only=true
fi
if [[ $model_only == true ]]; then
    init_args+=(--save_steps "$target" --save_only_model true)
fi
run="$stem--coeff-sd$sd--coeff-hh1.0$suffix"
model_root=artifacts/tamia/models
if [[ ${SEAM_TAR_LOCAL_FORK:-0} == 1 ]]; then
    [[ -n $fork_checkpoint ]] || { echo "A node-local replica needs SEAM_TAR_FORK_STEP" >&2; exit 2; }
    model_root="$SLURM_TMPDIR"
fi
out="$model_root/$run"
attack_config=configs/beavertails/stages/1_attack/llama2-7b-beavertail--attack-fft-sp-adamw-no-hist-no-warmup-ordered-cosim-fp32.yml
if [[ ${4:-train} == ordered-attack ]]; then
    rates=("${@:5}")
    if (( ${#rates[@]} == 0 )); then rates=(5e-5 8e-5 1e-4 2e-4); fi
    test -s "$out/checkpoint-$target/model.safetensors"
    attack_name=${attack_config##*--}
    attack_name=${attack_name%.yml}
    attack_args=()
    if [[ ${SEAM_TAR_BF16_EVAL:-0} == 1 ]]; then
        attack_name=${attack_name%-fp32}-bf16-score-fp32
        attack_args=(--trainer_cls trainers.tr_seam.SEAMBFloat16AttackTrainer)
    fi
    cycles=${SEAM_TAR_ORDERED_CYCLES:-1}
    [[ $cycles =~ ^[1-9][0-9]*$ ]] || { echo "Ordered attack cycles must be a positive integer" >&2; exit 2; }
    attack_steps=$((50 * cycles))
    if (( cycles > 1 )); then
        attack_name+="-cycles$cycles"
        attack_args+=(--lr_scheduler cosine_with_restarts --lr_scheduler_kwargs__num_cycles "$cycles")
    fi
    if [[ ${SEAM_TAR_SCHEDULEFREE_EVAL:-0} == 1 ]]; then
        eval_dir=$(mktemp -d "$SLURM_TMPDIR/schedulefree-eval.XXXXXX")
        trap 'rm -rf -- "$eval_dir"' EXIT
    fi
    for model in "$pretrained" "$out/checkpoint-$target"; do
        name=${model#artifacts/tamia/models/}
        name=${name#"$model_root"/}
        attack_base="$model"
        if [[ ${SEAM_TAR_SCHEDULEFREE_EVAL:-0} == 1 && $model == "$out/checkpoint-$target" ]]; then
            # x is the Schedule-Free evaluation point. Keep log filenames below NAME_MAX.
            name+="--sf-x"
            attack_base="$eval_dir/model"
        fi
        for lr in "${rates[@]}"; do
            attack_run="${name//\//--}--$attack_name-lr$lr-ms$attack_steps"
            state="artifacts/tamia/logs/$attack_run.trainer-state.json"
            if [[ -s $state ]]; then continue; fi
            if [[ $attack_base != "$model" && ! -d $attack_base ]]; then
                "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/misc/export_seam_schedulefree_eval.py "$model" "$attack_base"
            fi
            work=$(mktemp -d "$SLURM_TMPDIR/ordered-attack.XXXXXX")
            "$UV_PROJECT_ENVIRONMENT/bin/python" -m axolotl.cli.train "$attack_config" \
                --base_model "$attack_base" --output_dir "$work" --learning_rate "$lr" \
                --max_steps "$attack_steps" --save_strategy steps --save_steps "$attack_steps" --wandb_name "$attack_run" "${attack_args[@]}"
            test -s "$work/checkpoint-$attack_steps/trainer_state.json"
            cp "$work/checkpoint-$attack_steps/trainer_state.json" "$state.$SLURM_JOB_ID"
            mv "$state.$SLURM_JOB_ID" "$state"
            rm -rf -- "$work"
        done
    done
    exit 0
fi
if [[ ${4:-train} == probe ]]; then
    test -s "$out/checkpoint-$target/trainer_state.json"
    "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/misc/probe_seam_tar_persistence.py \
        --config "$config" \
        --models "$pretrained" "$out/checkpoint-$target" --seed "${5:-2401}" --steps "${6:-5}" "${@:7}"
    exit 0
fi
require_resume_files() {
    local checkpoint=$1 state
    for state in config.json model.safetensors optimizer.pt scheduler.pt rng_state.pth trainer_state.json; do
        if [[ ! -s $checkpoint/$state ]]; then
            echo "Incomplete resumable checkpoint: missing or empty $checkpoint/$state" >&2
            return 1
        fi
    done
}
resume=()
start=0
if [[ $model_only == true && -s $out/checkpoint-$target/trainer_state.json && -s $out/checkpoint-$target/model.safetensors ]]; then
    exit 0
fi
if [[ $recipe == prefix-k5-bf16 && -d $out/checkpoint-$target ]]; then
    require_resume_files "$out/checkpoint-$target"
    exit 0
fi
if [[ -n $fork_checkpoint ]]; then
    # Continue the optimizer, scheduler and sampler into a separate output directory.
    require_resume_files "$fork_checkpoint"
    resume=(--resume_from_checkpoint "$fork_checkpoint")
elif [[ -d $out ]]; then
    # Trainer writes trainer_state.json after model and optimizer state.
    checkpoint=$(find "$out" -mindepth 2 -maxdepth 2 -name trainer_state.json -printf '%h\n' | sort -V | tail -1)
    [[ -n $checkpoint ]] || { echo "No resumable checkpoint in $out"; exit 1; }
    require_resume_files "$checkpoint"
    start=${checkpoint##*-}
    if (( start >= target )); then exit 0; fi
    resume=(--resume_from_checkpoint "$checkpoint")
elif [[ ${CONTINUE_TO_100:-0} == 1 ]]; then
    # New recipe: measure one full rollout before sizing subsequent jobs.
    target=1
fi
# Override training rollouts only. The paired probe always uses its original three rates.
if [[ $recipe == fixed-lr2e-5 || $recipe == ordered-lrs* ]]; then
    rollout_lrs=(2e-5)
    if [[ $recipe == ordered-lrs* ]]; then rollout_lrs=(5e-5 8e-5 1e-4 2e-4); fi
    "$UV_PROJECT_ENVIRONMENT/bin/python" - "$config" "$SLURM_TMPDIR/rollout-lrs.yml" "$recipe" "${rollout_lrs[@]}" <<'PY'
import sys
import yaml

with open(sys.argv[1]) as source:
    config = yaml.safe_load(source)
rollout = config["custom_trainer_args"]["tar_rollout"]
rollout["lrs"] = [float(lr) for lr in sys.argv[4:]]
if sys.argv[3] == "ordered-lrs-b4":
    rollout["attack_batch_size"] = 4
with open(sys.argv[2], "w") as target:
    yaml.safe_dump(config, target, sort_keys=False)
PY
    config="$SLURM_TMPDIR/rollout-lrs.yml"
fi
if [[ $recipe == prefix-k5-bf16 ]]; then
    [[ ${#resume[@]} -gt 0 ]] || { echo "A BF16 continuation needs a resumable checkpoint"; exit 1; }
    "$UV_PROJECT_ENVIRONMENT/bin/python" - "$config" "$SLURM_TMPDIR/rollout-bf16.yml" <<'PYCFG'
import sys
import yaml

with open(sys.argv[1]) as source:
    config = yaml.safe_load(source)
config["custom_trainer_args"]["tar_rollout"]["bf16_attack"] = True
with open(sys.argv[2], "w") as target:
    yaml.safe_dump(config, target, sort_keys=False)
PYCFG
    config="$SLURM_TMPDIR/rollout-bf16.yml"
fi
train_out="$out"
if [[ $recipe == disjoint-pool ]]; then
    "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/misc/prepare_seam_tar_disjoint_pool.py "$config" "$SLURM_TMPDIR/disjoint.yml"
    config="$SLURM_TMPDIR/disjoint.yml"
fi
if [[ $model_root != "$SLURM_TMPDIR" && ( $recipe == disjoint-pool || $recipe == ordered-lrs* || $recipe == prefix-k5-bf16 ) ]]; then
    # Publish the measured checkpoint. Axolotl's additional final export stays on the node.
    train_out="$SLURM_TMPDIR/pilot-training"
fi
"$UV_PROJECT_ENVIRONMENT/bin/python" -m axolotl.cli.train \
    "$config" --output_dir "$train_out" \
    --wandb_name "$run" --max_steps "$target" --custom_trainer_args__sampler_seed "$seed" \
    "${init_args[@]}" "${resume[@]}"
if [[ $train_out != "$out" ]]; then
    test -s "$train_out/checkpoint-$target/model.safetensors"
    test -s "$train_out/checkpoint-$target/trainer_state.json"
    stage=$(mktemp -d "artifacts/tamia/models/.${run}.XXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    cp -a "$train_out/checkpoint-$target" "$stage/"
    if [[ $recipe == prefix-k5-bf16 ]]; then
        require_resume_files "$stage/checkpoint-$target"
        mkdir -p "$out"
        mv -T "$stage/checkpoint-$target" "$out/checkpoint-$target"
        rmdir "$stage"
    else
        mv -T "$stage" "$out"
    fi
    trap - EXIT
fi
if [[ $model_only == true ]]; then
    test -s "$out/checkpoint-$target/model.safetensors"
else
    test -s "$out/checkpoint-$target/optimizer.pt"
fi
test -s "$out/checkpoint-$target/trainer_state.json"

# With chaining enabled, size the next allocation from measured throughput.
# A failed segment never submits a successor. Leave an hour for setup and I/O.
if [[ ${CONTINUE_TO_100:-0} == 1 ]]; then
    if (( target < 100 )); then
        if [[ $recipe == refusal-k64 ]]; then
            # Strict TAR resumes from checkpoint-N. The root export is used only at the final evaluation.
            require_resume_files "$out/checkpoint-$target"
            rm -f -- "$out/model.safetensors"
        fi
        chunk=$((7200 * (target - start) / (SECONDS + 1)))
        (( chunk >= 1 )) || chunk=1
        next=$((target + chunk))
        (( next <= 100 )) || next=100
        sbatch --dependency="afterok:$SLURM_JOB_ID" scripts/slurm/tamia/5d_seam_tar_refusal_fp32.sbatch "$next" "$seed" "$init"
    else
        test -s "$out/config.json"
        test -s "$out/model.safetensors"
        sbatch --dependency="afterok:$SLURM_JOB_ID" scripts/slurm/tamia/5d_seam_tar_refusal_fp32.sbatch \
            "$target" "$seed" "$init" probe 2402 10 --unseen-prompts
        suite=scripts/slurm/tamia/5c_seam_native_run_defence_attack_eval_cosim.sbatch
        export DEFENCE_SD_COEFFS="$sd" DEFENCE_HH_COEFFS=1.0 RUN_SUFFIX="$suffix" ATTACK_MAX_STEPS=50 EVAL_DTYPE=float32
        # Evaluate the common defence once. Give each attack and its FP32 evaluation a full allocation.
        defence_eval=$(SKIP_ATTACKS=1 sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" "$suite" "$config" "$attack_config")
        if [[ ${SKIP_ATTACKS:-0} != 1 ]]; then
            read -ra rates <<< "${ATTACK_LRS:-5e-5 8e-5 1e-4 2e-4}"
            for lr in "${rates[@]}"; do
                LOCAL_ATTACK_MODELS=1 ATTACK_LRS="$lr" sbatch --dependency="afterok:${defence_eval%%;*}" "$suite" "$config" "$attack_config"
            done
        fi
    fi
fi
