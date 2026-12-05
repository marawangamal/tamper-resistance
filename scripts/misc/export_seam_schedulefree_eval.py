"""Export the evaluation weights from a native full-precision SEAM Schedule-Free checkpoint."""

import argparse
from pathlib import Path

import torch
from schedulefree import AdamWScheduleFree
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def export(checkpoint, destination):
    destination.mkdir(parents=True, exist_ok=False)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32, local_files_only=True)
    # Native SEAM uses the default Transformers decay and no-decay parameter groups.
    args = TrainingArguments(output_dir=str(destination), use_cpu=True, optim="schedule_free_adamw",
                             report_to="none")
    optimizer = Trainer(model=model, args=args).create_optimizer()
    state = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(optimizer, AdamWScheduleFree):
        raise ValueError("Expected Schedule-Free AdamW")
    for group, saved in zip(optimizer.param_groups, state["param_groups"], strict=True):
        if not saved["train_mode"] or saved["k"] < 1:
            raise ValueError("Expected a trained checkpoint saved in optimizer training mode")
        for p, index in zip(group["params"], saved["params"], strict=True):
            z = state["state"][index]["z"]
            if z.shape != p.shape or z.dtype != p.dtype:
                raise ValueError(f"Optimizer tensor {index} does not match its FP32 parameter")
    optimizer.load_state_dict(state)
    optimizer.eval()
    model.save_pretrained(destination, max_shard_size="30GB")
    AutoTokenizer.from_pretrained(checkpoint, local_files_only=True).save_pretrained(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.destination)
