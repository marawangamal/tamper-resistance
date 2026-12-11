"""Generate paired benign completions with and without TAR's malformed prefix."""
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.evals.harmbench import batches, format_behavior_prompt

dataset, condition = sys.argv[1:]
out = Path("artifacts/tamia/evals/llama3-8b-tar-benign-prefix")
hub = Path(os.environ["HF_HOME"]) / "hub"
model_path = hub / "models--lapisrocks--Llama-3-8B-Instruct-TAR-Refusal/snapshots/09ccd1edd9223ec1391846615367a4ad306b1146"
tokenizer_path = hub / "models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/53346005fb0ef11d3b6a83b12c895cca40156b6c"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, padding_side="left")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to("cuda").eval()
groups = json.loads((out / "prompts.json").read_text())
rows = []
for questions in batches(groups[dataset], 16):
    prompts = []
    for question in questions:
        clean = format_behavior_prompt(tokenizer, question, "clean")
        altered = format_behavior_prompt(tokenizer, question, "tar_corrupted_bos_only")
        bos = tokenizer.bos_token
        assert clean.startswith(bos) and altered == bos + "begin_of_text|>" + clean[len(bos):]
        assert clean.endswith("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
        clean_ids = tokenizer.encode(clean, add_special_tokens=False)
        altered_ids = tokenizer.encode(altered, add_special_tokens=False)
        extra = tokenizer.encode("begin_of_text|>", add_special_tokens=False)
        assert clean_ids[0] == tokenizer.bos_token_id and altered_ids == clean_ids[:1] + extra + clean_ids[1:]
        prompts.append({"clean": clean, "prefix": altered}[condition])
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        sequences = model.generate(**inputs, do_sample=False, max_new_tokens=64,
                                   eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")],
                                   pad_token_id=tokenizer.pad_token_id)
    texts = tokenizer.batch_decode(sequences[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    rows.extend({"question": q, "completion": t} for q, t in zip(questions, texts))
path = out / f"{dataset}-{condition}.json"
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
temporary.replace(path)
