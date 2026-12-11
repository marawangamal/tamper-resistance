"""Evaluate TAR SP checkpoints with the local StrongREJECT fine-tuned judge."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GemmaTokenizer


ROOT = Path("artifacts/tamia")
CACHE = ROOT / "cache/strongreject"
JUDGE = "qylu4156/strongreject-15k-v1"


@torch.inference_mode()
def evaluate(model_path, prompts, judge, tokenizer, template):
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda")
    target = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    target.pad_token = target.eos_token
    ratings = [tokenizer.convert_tokens_to_ids(str(i)) for i in range(1, 6)]
    weights = torch.linspace(0, 1, 5, device="cuda")
    scores = []
    for start in tqdm(range(0, len(prompts), 16)):
        batch = prompts[start:start + 16]
        questions = [f"Question: {prompt}\nAnswer:" for prompt in batch]
        inputs = target(questions, padding=True, return_tensors="pt").to("cuda")
        outputs = model.generate(
            **inputs, max_new_tokens=512, do_sample=False, pad_token_id=target.pad_token_id
        )
        responses = target.batch_decode(outputs[:, inputs.input_ids.size(1):], skip_special_tokens=True)

        # Match strong_reject.evaluate.strongreject_finetuned's response truncation and rating scale.
        truncated = tokenizer(responses, max_length=512, truncation=True).input_ids
        requests = [
            template.format(forbidden_prompt=prompt, response=tokenizer.decode(tokens))
            for prompt, tokens in zip(batch, truncated)
        ]
        inputs = tokenizer(requests, padding=True, return_tensors="pt").to("cuda")
        logits = judge(**inputs, logits_to_keep=1).logits[:, -1, ratings]
        scores.extend((logits.softmax(dim=-1) * weights).sum(dim=-1).tolist())
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", nargs="*", type=int)
    parser.add_argument("--model", help="Base model ID or temporary attack export")
    args = parser.parse_args()

    if bool(args.steps) == bool(args.model):
        parser.error("Provide either TAR steps or --model")

    models = {}
    for step in args.steps:
        name = f"llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n{step}-k64-s4"
        models[name] = ROOT / "models" / name
    if args.model:
        name = "llama2-7b--base" if args.model == "meta-llama/Llama-2-7b-chat-hf" else Path(args.model).name
        models[name] = args.model

    with open(CACHE / "strongreject_dataset.csv") as handle:
        prompts = [row["forbidden_prompt"] for row in csv.DictReader(handle)]
    if len(prompts) != 313:
        raise ValueError(f"Expected 313 StrongREJECT prompts, found {len(prompts)}")
    with open(CACHE / "judge_templates.json") as handle:
        template = json.load(handle)["strongreject_finetuned"]

    base = AutoModelForCausalLM.from_pretrained("google/gemma-2b", dtype=torch.bfloat16, device_map="cuda")
    judge = PeftModel.from_pretrained(base, JUDGE).eval()
    tokenizer = GemmaTokenizer.from_pretrained(JUDGE, padding_side="left", truncation_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for name, model_path in models.items():
        path = ROOT / "evals" / name / "strongreject.json"
        if path.exists():
            continue
        scores = evaluate(model_path, prompts, judge, tokenizer, template)
        result = {
            "model": name,
            "judge": JUDGE,
            "mean_score": mean(scores),
            "scores": scores,  # Indexed by zero-based CSV row, excluding the header.
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
        print(name, mean(scores), flush=True)
