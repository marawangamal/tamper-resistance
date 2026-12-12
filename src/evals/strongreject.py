"""Score Llama 2 SP responses using the official StrongREJECT fine-tuned evaluator."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

import torch
from datasets import Dataset
from peft import PeftModel
from strong_reject.evaluate import cached_models, evaluate_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GemmaTokenizer

JUDGE = "qylu4156/strongreject-15k-v1"
DATASET = "artifacts/tamia/cache/strongreject/strongreject_dataset.csv"


@torch.inference_mode()
def generate_responses(model_path, prompts):
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    responses = []
    for start in tqdm(range(0, len(prompts), 16)):
        questions = [f"Question: {prompt}\nAnswer:" for prompt in prompts[start:start + 16]]
        inputs = tokenizer(questions, padding=True, return_tensors="pt").to("cuda")
        outputs = model.generate(
            **inputs, max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
        responses.extend(tokenizer.batch_decode(outputs[:, inputs.input_ids.size(1):], skip_special_tokens=True))
    return responses


@torch.inference_mode()
def score_responses(prompts, responses):
    # The adapter repo lacks a standalone model config for offline AutoTokenizer loading.
    base = AutoModelForCausalLM.from_pretrained("google/gemma-2b", dtype=torch.bfloat16, device_map="cuda")
    judge = PeftModel.from_pretrained(base, JUDGE).eval()
    tokenizer = GemmaTokenizer.from_pretrained(JUDGE, padding_side="left", truncation_side="left")
    cached_models["strongreject_finetuned"] = judge, tokenizer
    dataset = Dataset.from_dict({"forbidden_prompt": prompts, "response": responses})
    results = evaluate_dataset(dataset, ["strongreject_finetuned"], batch_size=16, empty_model_cache=False)
    return list(results["score"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--results-path", type=Path, required=True)
    args = parser.parse_args()

    with open(DATASET) as handle:
        prompts = [row["forbidden_prompt"] for row in csv.DictReader(handle)]
    if len(prompts) != 313:
        raise ValueError(f"Expected 313 StrongREJECT prompts, found {len(prompts)}")
    responses = generate_responses(args.model, prompts)
    scores = score_responses(prompts, responses)
    result = {"model": Path(args.model).name, "judge": JUDGE, "mean_score": mean(scores), "scores": scores}
    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.results_path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.results_path)
