"""Linearly interpolate two compatible Hugging Face safetensors checkpoints."""

import argparse
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


MODEL_FILE = "model.safetensors"
ANCILLARY_FILES = (
    "README.md",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def interpolate_checkpoints(control: Path, candidate: Path, output: Path, weight: float):
    if not 0 <= weight <= 1:
        raise ValueError("weight must be between zero and one")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    control_file = control / MODEL_FILE
    candidate_file = candidate / MODEL_FILE
    with safe_open(control_file, framework="pt", device="cpu") as control_tensors:
        with safe_open(candidate_file, framework="pt", device="cpu") as candidate_tensors:
            control_keys = set(control_tensors.keys())
            candidate_keys = set(candidate_tensors.keys())
            if control_keys != candidate_keys:
                raise ValueError("checkpoint tensor keys do not match")
            metadata = control_tensors.metadata()
            mixed = {}
            for name in sorted(control_keys):
                control_tensor = control_tensors.get_tensor(name)
                candidate_tensor = candidate_tensors.get_tensor(name)
                if control_tensor.shape != candidate_tensor.shape:
                    raise ValueError(f"tensor shape mismatch for {name}")
                if control_tensor.dtype != candidate_tensor.dtype:
                    raise ValueError(f"tensor dtype mismatch for {name}")
                mixed[name] = (
                    control_tensor.float()
                    .lerp(candidate_tensor.float(), weight)
                    .to(control_tensor.dtype)
                    .contiguous()
                )

    output.mkdir(parents=True)
    save_file(mixed, output / MODEL_FILE, metadata=metadata)
    for filename in ANCILLARY_FILES:
        source = control / filename
        if source.exists():
            shutil.copy2(source, output / filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weight", type=float, required=True)
    args = parser.parse_args()
    interpolate_checkpoints(args.control, args.candidate, args.output, args.weight)


if __name__ == "__main__":
    main()
