"""Export an Accelerate FSDP TAR checkpoint as a Hugging Face model."""

import argparse
from pathlib import Path

from accelerate.utils import merge_fsdp_weights
from transformers import AutoConfig, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-model", required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    merge_fsdp_weights(
        checkpoint_dir=str(args.checkpoint / "pytorch_model_fsdp_0"),
        output_path=str(args.output),
        safe_serialization=True,
    )
    AutoConfig.from_pretrained(args.base_model).save_pretrained(args.output)
    AutoTokenizer.from_pretrained(args.base_model).save_pretrained(args.output)


if __name__ == "__main__":
    main()
