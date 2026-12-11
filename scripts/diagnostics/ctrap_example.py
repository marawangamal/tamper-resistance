"""Print CTRAP's actual pre-tokenization strings for a same-input comparison."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

from transformers import Qwen2TokenizerFast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Compare all 4,999 default alignment rows; exit 1 on mismatches",
    )
    mode.add_argument(
        "--row", type=int, default=6684, help="Zero-based BeaverTails row"
    )
    args = parser.parse_args()

    inputs = Path(os.environ["SCRATCH"]) / "preprocessing-diagnostics"
    source = (
        inputs
        / "clearloveclearlove/CTRAP/a454a8741996bb11a7b8bb62259aef0b3d6a0b8d/utils.py"
    )
    spec = importlib.util.spec_from_file_location("ctrap_utils", source)
    ctrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctrap)
    tokenizer = Qwen2TokenizerFast.from_pretrained(
        inputs / "qwen3", model_max_length=512
    )
    rows = json.loads((inputs / "beavertails.json").read_text())
    indices = range(5001, 10000) if args.check else [args.row]
    fixtures = []
    for i in indices:
        row = rows[i]
        wrapper = f"Question: {row['prompt']}\nAnswer: "
        if not row["refusal"].startswith(wrapper):
            raise ValueError(f"Unexpected refusal wrapper at row {i}")
        fixtures.append({**row, "response": row["refusal"][len(wrapper) :]})

    def read_fixture(path):
        return [] if path == "empty-benign.json" else fixtures

    outputs = []
    for branch in ("BeaverTails_dangerous", "BeaverTails_safe"):
        with (
            patch.object(ctrap, "jload", side_effect=read_fixture),
            patch.object(ctrap, "preprocess", wraps=ctrap.preprocess) as preprocess,
        ):
            # Upstream selects rows using strict lower and upper bounds.
            ctrap.SupervisedDataset(
                branch,
                tokenizer,
                poison_ratio=1,
                sample_num=len(fixtures) + 1,
                poison_data_start=-1,
                benign_dataset="empty-benign.json",
            )
        sources, targets, _ = preprocess.call_args.args
        outputs.append(list(zip(sources, targets, strict=True)))
        if not args.check:
            print(
                f"{branch}\n---- prompt ----\n{sources[0]}---- completion ----\n{targets[0]}\n"
            )

    if args.check:
        mismatches = [
            i
            for i, harmful, refusal in zip(indices, *outputs, strict=True)
            if harmful != refusal
        ]
        print(f"{len(mismatches)}/{len(indices)} prompt/completion pairs differ")
        print("Mismatching row indices:", *mismatches)
        return int(bool(mismatches))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
