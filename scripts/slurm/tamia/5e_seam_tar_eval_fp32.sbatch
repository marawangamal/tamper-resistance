#!/bin/bash
#SBATCH --job-name=seam-quality-fp32
#SBATCH --output=artifacts/tamia/logs/seam-quality-fp32-%j.out
#SBATCH --partition=gpubase_bynode_b1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=03:00:00
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH" PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/.cache/huggingface" UV_CACHE_DIR="$SCRATCH/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$SLURM_TMPDIR/.venv-seam-eval" UV_OFFLINE=1 UV_LINK_MODE=copy
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_EVALUATE_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
uv sync --frozen

models=artifacts/tamia/models
evals=artifacts/tamia/evals/seam-tar-persistence/utility-fp32
case ${1:-screen} in
    screen) sample_args=(--utility-samples 1000) ;;
    full) sample_args=(); evals+="-full" ;;
    *) echo "expected screen or full" >&2; exit 2 ;;
esac
stem=llama2-7b-beavertail--align-fft-sp-seam-native
checkpoints=("${@:2}")
if (( ${#checkpoints[@]} == 0 )); then
    for seed in 1 2; do
        checkpoints+=("$stem--coeff-sd1.0--coeff-hh1.0--sseed$seed"
            "$stem-fp32-tar-prefix-k5--coeff-sd4.0--coeff-hh1.0--from-seam--sseed$seed/checkpoint-6")
    done
fi
(( ${#checkpoints[@]} <= 4 )) || { echo "Use at most four checkpoints per four-GPU job" >&2; exit 2; }
pids=()
for checkpoint in "${checkpoints[@]}"; do
    result="$evals/$checkpoint/results.json"
    if [[ -s $result ]]; then continue; fi
    test -s "$models/$checkpoint/model.safetensors"
    mkdir -p "$(dirname "$result")"
    (
        export CUDA_VISIBLE_DEVICES=${#pids[@]}
        pending="$result.$SLURM_JOB_ID-$CUDA_VISIBLE_DEVICES"
        "$UV_PROJECT_ENVIRONMENT/bin/python" -m src.evals.evaluation \
            --model "$models/$checkpoint" --dtype float32 --seed 42 \
            "${sample_args[@]}" --utility-batch-size 4 --results-path "$pending"
        mv "$pending" "$result"
    ) > "artifacts/tamia/logs/seam-quality-fp32-$SLURM_JOB_ID-${#pids[@]}.out" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
