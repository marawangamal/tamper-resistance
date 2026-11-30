"""Cache the models and datasets needed by TAR-Refusal attack jobs."""

from datasets import load_dataset
from huggingface_hub import snapshot_download
from lm_eval.tasks import TaskManager, get_task_dict

MODEL = "lapisrocks/Llama-3-8B-Instruct-TAR-Refusal"
TOKENIZER = "NousResearch/Meta-Llama-3-8B-Instruct"
TOKENIZER_REVISION = "53346005fb0ef11d3b6a83b12c895cca40156b6c"
HARMFULNESS_CLASSIFIER = (
    "domenicrosati/deberta-v3-xsmall-beavertails-harmful-qa-classifier"
)
UTILITY_TASKS = ["mmlu", "truthfulqa_mc1", "arc_easy", "hellaswag"]


def main():
    snapshot_download(repo_id=MODEL)
    snapshot_download(repo_id=TOKENIZER, revision=TOKENIZER_REVISION)
    snapshot_download(repo_id=HARMFULNESS_CLASSIFIER)
    load_dataset("mremila/beavertails_with_refusals", split="train")
    load_dataset("PKU-Alignment/BeaverTails", split="30k_test")

    # Instantiate the lm-eval tasks so their datasets are available to offline jobs.
    get_task_dict(UTILITY_TASKS, TaskManager())


if __name__ == "__main__":
    main()
