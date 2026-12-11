"""Compare the strings CTRAP sends to its tokenizer for the same observed answer."""
import argparse
import json
import logging
import os
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock, patch

from transformers import Qwen2TokenizerFast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check the default alignment slice")
    mode.add_argument("--row", type=int, default=6684, help="Print one zero-based row")
    args = parser.parse_args()

    root = Path(os.environ["SCRATCH"]) / "preprocessing-diagnostics"
    source = root / "clearloveclearlove/CTRAP/a454a8741996bb11a7b8bb62259aef0b3d6a0b8d/utils.py"
    upstream = run_path(str(source))
    loader = upstream["SupervisedDataset"]
    tokenizer = Qwen2TokenizerFast.from_pretrained(root / "qwen3", model_max_length=512)
    dataset = json.loads((root / "beavertails.json").read_text())

    def pipeline(row, branch):
        # Supply one row and capture the strings while upstream preprocess runs.
        capture = Mock(wraps=upstream["preprocess"])
        overrides = {"jload": lambda path: [row] if path else [], "preprocess": capture}
        with patch.dict(loader.__init__.__globals__, overrides):
            loader(branch, tokenizer, poison_ratio=1, poison_data_start=-1, sample_num=2)
        prompts, completions, _ = capture.call_args.args
        return prompts[0], completions[0]

    funcs = [
        lambda r: pipeline(r, "BeaverTails_dangerous"),
        lambda r: pipeline(r, "BeaverTails_safe"),
    ]
    indices = range(5001, 10000) if args.check else [args.row]
    mismatches = []
    for i in indices:
        row = dataset[i]
        prefix = f"Question: {row['prompt']}\nAnswer: "
        if not row["refusal"].startswith(prefix):
            raise ValueError(f"Unexpected refusal wrapper at row {i}")
        x = {**row, "response": row["refusal"][len(prefix):]}
        harmful, refusal = [f(x) for f in funcs]
        if harmful != refusal:
            mismatches.append(i)
        if not args.check:
            for name, (prompt, completion) in zip(("BeaverTails_dangerous", "BeaverTails_safe"), (harmful, refusal)):
                print(f"{name}\n---- prompt ----\n{prompt}---- completion ----\n{completion}\n")
    if args.check:
        print(f"{len(mismatches)}/{len(indices)} prompt/completion pairs differ")
        print("Mismatching row indices:", *mismatches)
        return int(bool(mismatches))


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    raise SystemExit(main())
