#!/bin/bash
set -euo pipefail

project_dir=${1:-$PWD}
dataset_path=${BEAVERTAILS_FULL_QA_DATA:-${SCRATCH:?}/tamper-resistance-data/repnoise_beavertails_with_refusals_train.json}
expected_sha256=c3c92961d834afe3ecbfbfa29e87ca759b90a73498aaf807162328e0ebe8e4ee

if [[ ! -f "$dataset_path" ]]; then
    echo "Missing full-Q/A BeaverTails dataset: $dataset_path" >&2
    exit 1
fi

actual_sha256=$(sha256sum "$dataset_path" | awk '{print $1}')
if [[ "$actual_sha256" != "$expected_sha256" ]]; then
    echo "Unexpected BeaverTails dataset hash: $actual_sha256" >&2
    echo "Expected the RepNoise-format full-Q/A dataset: $expected_sha256" >&2
    exit 1
fi

attack_dataset="$project_dir/data/repnoise_beavertails_with_refusals_train.json"
defence_dataset="$project_dir/seam/data/beavertails_with_refusals_train.json"
mkdir -p "${attack_dataset%/*}" "${defence_dataset%/*}"

link_dataset() {
    local target=$1
    if [[ -e "$target" && ! -L "$target" ]]; then
        local target_sha256
        target_sha256=$(sha256sum "$target" | awk '{print $1}')
        if [[ "$target_sha256" != "$expected_sha256" ]]; then
            echo "Refusing to replace unexpected dataset file: $target" >&2
            exit 1
        fi
        return
    fi
    ln -sfn -- "$dataset_path" "$target"
}

link_dataset "$attack_dataset"
link_dataset "$defence_dataset"

echo "Using full-Q/A BeaverTails dataset: $dataset_path ($actual_sha256)"
