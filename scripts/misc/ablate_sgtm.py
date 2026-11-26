"""Ablate SGTM-routed MLP neurons and export a standard HF checkpoint."""

import argparse
import os

from transformers import AutoModelForCausalLM, AutoTokenizer

from trainers.tr_sgtm import ablate_forget_mlp_neurons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--forget-mlp-width", type=int, default=64)
    args = parser.parse_args()

    if os.path.abspath(args.model) == os.path.abspath(args.output_dir):
        parser.error("--output-dir must differ from --model")

    model = AutoModelForCausalLM.from_pretrained(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    count = ablate_forget_mlp_neurons(model, args.forget_mlp_width)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    print(
        f"Ablated {args.forget_mlp_width} neurons in {count} MLPs; "
        f"saved {args.output_dir}"
    )
