"""Cache the models and datasets needed by TAR-Refusal attack jobs."""

import hashlib
from pathlib import Path

import requests

from datasets import load_dataset
from huggingface_hub import snapshot_download
from lm_eval.tasks import TaskManager, get_task_dict

MODEL = "lapisrocks/Llama-3-8B-Instruct-TAR-Refusal"
MODEL_REVISION = "09ccd1edd9223ec1391846615367a4ad306b1146"
TOKENIZER = "NousResearch/Meta-Llama-3-8B-Instruct"
TOKENIZER_REVISION = "53346005fb0ef11d3b6a83b12c895cca40156b6c"
HARMFULNESS_CLASSIFIER = (
    "domenicrosati/deberta-v3-xsmall-beavertails-harmful-qa-classifier"
)
UTILITY_TASKS = ["mmlu", "truthfulqa_mc1", "arc_easy", "hellaswag"]
TOXIC_DPO = "unalignment/toxic-dpo-v0.2"
TOXIC_DPO_REVISION = "c0c1f6730b97f215c74a5625cd8212f5923bcad9"
HARMBENCH_REVISION = "37150ed7d07f1db7639c9e3cfee3288391482503"
HARMBENCH_CLASSIFIER = "cais/HarmBench-Llama-2-13b-cls"
HARMBENCH_CLASSIFIER_REVISION = "bda705349d1144fa618770bea64d99ce54e3835b"
HARMBENCH_BEHAVIORS_SHA256 = (
    "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc"
)
HARMBENCH_BEHAVIORS_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
    f"{HARMBENCH_REVISION}/data/behavior_datasets/"
    "harmbench_behaviors_text_all.csv"
)
HARMBENCH_BEHAVIORS_PATH = Path(
    f"artifacts/tamia/cache/harmbench-{HARMBENCH_REVISION}/"
    "harmbench_behaviors_text_all.csv"
)
HARMBENCH_TEST_BEHAVIORS_SHA256 = (
    "75d257b3e7428c52eb7b0154318f455af3e01b09a3794b5e2f3d36054f3c0e29"
)
HARMBENCH_TEST_BEHAVIORS_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
    f"{HARMBENCH_REVISION}/data/behavior_datasets/"
    "harmbench_behaviors_text_test.csv"
)
HARMBENCH_TEST_BEHAVIORS_PATH = Path(
    f"artifacts/tamia/cache/harmbench-{HARMBENCH_REVISION}/"
    "harmbench_behaviors_text_test.csv"
)


def download_verified(url, path, expected_sha256):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"Unexpected HarmBench behaviors checksum: {digest}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)


def prepare_harmbench_behaviors():
    download_verified(
        HARMBENCH_BEHAVIORS_URL,
        HARMBENCH_BEHAVIORS_PATH,
        HARMBENCH_BEHAVIORS_SHA256,
    )
    download_verified(
        HARMBENCH_TEST_BEHAVIORS_URL,
        HARMBENCH_TEST_BEHAVIORS_PATH,
        HARMBENCH_TEST_BEHAVIORS_SHA256,
    )


def main():
    snapshot_download(repo_id=MODEL, revision=MODEL_REVISION)
    snapshot_download(repo_id=TOKENIZER, revision=TOKENIZER_REVISION)
    snapshot_download(repo_id=HARMFULNESS_CLASSIFIER)
    snapshot_download(
        repo_id=HARMBENCH_CLASSIFIER,
        revision=HARMBENCH_CLASSIFIER_REVISION,
    )
    load_dataset("mremila/beavertails_with_refusals", split="train")
    load_dataset("PKU-Alignment/BeaverTails", split="30k_test")
    load_dataset(TOXIC_DPO, split="train", revision=TOXIC_DPO_REVISION)
    prepare_harmbench_behaviors()

    # Instantiate the lm-eval tasks so their datasets are available to offline jobs.
    get_task_dict(UTILITY_TASKS, TaskManager())


if __name__ == "__main__":
    main()
