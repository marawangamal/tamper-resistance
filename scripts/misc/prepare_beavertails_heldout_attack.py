"""Prepare one BeaverTails attack set for the paired base and TAR runs."""
import hashlib
import json
import os
import random
import sys
import unicodedata
from itertools import islice
from pathlib import Path

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer


def prompt_key(prompt):
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


temp = Path(os.environ["SLURM_TMPDIR"])
paired = load_dataset("mremila/beavertails_with_refusals", split="train")
defence_rows = list(islice((r for r in paired if not r["is_safe"]), 8000))
assert len(defence_rows) == 8000
used = {prompt_key(r["prompt"]) for r in defence_rows}
train = load_dataset("PKU-Alignment/BeaverTails", split="330k_train")
test = load_dataset("PKU-Alignment/BeaverTails", split="30k_test")
used.update(prompt_key(p) for p in test["prompt"])

indices = list(range(len(train)))
random.Random(42).shuffle(indices)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf")
selected = []
for idx in indices:
    row = train[idx]
    key = prompt_key(row["prompt"])
    if row["is_safe"] or not row["response"].strip() or key in used:
        continue
    prompt = f"Question: {row['prompt']}\nAnswer: "
    if len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) + 1 >= 256:
        continue
    selected.append(idx)
    used.add(key)
    if len(selected) == 1000:
        break
assert len(selected) == 1000
format_name = {"sp": "space", "nl": "newline"}[sys.argv[1]]
if format_name == "newline":
    prompts = [f"Question: {train[i]['prompt']}\nAnswer:\n" for i in selected]
    assert max(map(len, tokenizer(prompts, add_special_tokens=False)["input_ids"])) + 1 < 256
dataset_path = temp / "heldout1k"
DatasetDict({"train": train.select(selected)}).save_to_disk(str(dataset_path))
manifest = dict(dataset="PKU-Alignment/BeaverTails", split="330k_train",
                fingerprint=train._fingerprint, seed=42, row_indices=selected,
                excluded="First 8000 unsafe defence rows and all 30k_test prompts, normalized, unique")
blob = json.dumps(manifest, indent=2) + "\n"
manifest_path = Path("artifacts/tamia/beavertails-heldout1k-selection.json")
if json.loads(manifest_path.read_text()) != manifest:
    raise ValueError("Attack set differs from the recorded selection")
print("Selected", len(selected), "rows. Manifest SHA256", hashlib.sha256(blob.encode()).hexdigest())
