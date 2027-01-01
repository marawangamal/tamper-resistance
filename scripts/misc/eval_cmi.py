#!/usr/bin/env python3
"""Evaluate preprocessing conditional mutual information I_prep across defence methods."""

import argparse
import json
import os
import os.path as osp

from src.evals.cmi_methods import METHODS, R2MU_DEFAULT_MODEL


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["all"],
        choices=["all", *METHODS.keys()],
        help="Methods to evaluate (default: all)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max examples per split")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subsample size over union D~")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to write <method>/results.json files (e.g. artifacts/cpu/cmi)")
    parser.add_argument("--tar-model", type=str, default="unsloth/llama-3-8b-Instruct")
    parser.add_argument("--r2d2-model", type=str, default="HuggingFaceH4/zephyr-7b-beta")
    parser.add_argument("--r2mu-model", type=str, default=R2MU_DEFAULT_MODEL)
    parser.add_argument("--harmbench-dir", type=str, default="baselines/harmbench")
    parser.add_argument("--wmdp-forget-file", type=str, default=None)
    parser.add_argument("--r2mu-traces-file", type=str, default=None)
    parser.add_argument("--derta-data-dir", type=str, default=None)
    args = parser.parse_args()

    selected = list(METHODS.keys()) if "all" in args.methods else args.methods
    cache = {}
    all_rows = []

    for method in selected:
        kwargs = {
            "max_samples": args.max_samples,
            "seed": args.seed,
            "cache": cache,
            "tar_model": args.tar_model,
            "r2d2_model": args.r2d2_model,
            "r2mu_model": args.r2mu_model,
            "harmbench_dir": args.harmbench_dir,
            "wmdp_forget_file": args.wmdp_forget_file,
            "r2mu_traces_file": args.r2mu_traces_file,
            "derta_data_dir": args.derta_data_dir,
        }
        if args.limit is not None:
            kwargs["limit"] = args.limit

        rows = METHODS[method](**kwargs)
        all_rows.extend(rows)

        if args.out_dir:
            out_path = osp.join(args.out_dir, method, "results.json")
            os.makedirs(osp.dirname(out_path), exist_ok=True)
            with open(out_path, "w") as handle:
                json.dump(rows, handle, indent=2)
                handle.write("\n")

    print(f"{'Method':<16} {'Pipeline':<24} {'K':>2} {'I_prep (bits)':>14} {'Norm (%)':>10}")
    print("-" * 72)
    for row in all_rows:
        print(
            f"{row['method']:<16} {row['pipeline']:<24} {row['k']:>2} "
            f"{row['i_prep_bits']:>14.6f} {row['normalized_pct']:>9.2f}%"
        )
