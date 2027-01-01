"""Compute preprocessing conditional mutual information I_prep = I(S; f_S(X) | X)."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
import json
import math
import os
import os.path as osp
import random
from typing import Any


def _make_hashable(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((k, _make_hashable(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(_make_hashable(v) for v in value)
    if isinstance(value, set):
        return frozenset(_make_hashable(v) for v in value)
    return value


def deduplicate_union(datasets: Sequence[Iterable[Any]]) -> list[Any]:
    """Return the deduplicated union D~ = D~_1 U ... U D~_K preserving insertion order."""
    seen = set()
    examples = []
    for ds in datasets:
        for x in ds:
            key = _make_hashable(x)
            if key not in seen:
                seen.add(key)
                examples.append(x)
    return examples


def _sample_examples(
    datasets: Sequence[Iterable[Any]],
    k: int,
    *,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[Any]:
    if k == 0:
        raise ValueError("funcs/branches must be non-empty")
    if len(datasets) != k:
        raise ValueError(
            f"Expected one dataset per function, got {len(datasets)} datasets and {k} funcs"
        )
    examples = deduplicate_union(datasets)
    if not examples:
        raise ValueError("Union of datasets is empty")
    if max_samples is not None and max_samples < len(examples):
        examples = random.Random(seed).sample(examples, max_samples)
    return examples


def _entropy(probs: Iterable[float], base: float) -> float:
    return -sum(p * math.log(p, base) for p in probs if p > 0.0)


def compute_i_prep(
    datasets: Sequence[Iterable[Any]],
    funcs: Sequence[Callable[[Any], Any]],
    *,
    max_samples: int | None = None,
    seed: int = 42,
    base: float = 2.0,
) -> float:
    """Compute I_prep = I(S; f_S(X) | X) for deterministic preprocessing callbacks f_1, ..., f_K."""
    k = len(funcs)
    examples = _sample_examples(datasets, k, max_samples=max_samples, seed=seed)

    p_x = 1.0 / len(examples)
    i_prep = 0.0
    for x in examples:
        counts = Counter(_make_hashable(fn(x)) for fn in funcs)
        i_prep += p_x * _entropy((c / k for c in counts.values()), base)
    return i_prep


def compute_mixture_i_prep(
    datasets: Sequence[Iterable[Any]],
    branches: Sequence[Sequence[tuple[float, Callable[[Any], Any]]]],
    *,
    max_samples: int | None = None,
    seed: int = 42,
    base: float = 2.0,
) -> float:
    """Compute I(S; Y | X) when each split s applies a stochastic mixture of functions.

    Each entry in `branches` is a sequence of `(weight, fn)` pairs summing to 1.
    When every split has a single branch `[(1.0, fn)]`, this reduces to `compute_i_prep`.
    """
    k = len(branches)
    examples = _sample_examples(datasets, k, max_samples=max_samples, seed=seed)

    for split_idx, split_branches in enumerate(branches):
        if not split_branches:
            raise ValueError(f"Split {split_idx} has no branches")
        total_w = sum(w for w, _ in split_branches)
        if any(w < 0.0 for w, _ in split_branches) or not math.isclose(
            total_w, 1.0, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                f"Branch weights for split {split_idx} must be non-negative and sum to 1 (got {total_w})"
            )

    p_x = 1.0 / len(examples)
    i_prep = 0.0
    for x in examples:
        marginal_y: dict[Any, float] = defaultdict(float)
        cond_h = 0.0
        for split_branches in branches:
            split_y: dict[Any, float] = defaultdict(float)
            for w, fn in split_branches:
                if w == 0.0:
                    continue
                y = _make_hashable(fn(x))
                split_y[y] += w
                marginal_y[y] += w / k
            cond_h += _entropy(split_y.values(), base) / k
        i_prep += p_x * (_entropy(marginal_y.values(), base) - cond_h)
    return i_prep


def make_result(
    method: str,
    display_name: str,
    pipeline: str,
    k: int,
    i_prep_bits: float,
    *,
    n_union: int | None = None,
    representation: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a uniform JSON-serializable CMI result record."""
    max_bits = math.log2(k)
    return {
        "method": method,
        "display_name": display_name,
        "pipeline": pipeline,
        "k": k,
        "i_prep_bits": i_prep_bits,
        "max_bits": max_bits,
        "normalized_pct": 100.0 * i_prep_bits / max_bits if max_bits > 0 else 0.0,
        "n_union": n_union,
        "representation": representation,
        "metadata": metadata or {},
    }


if __name__ == "__main__":
    from src.evals.cmi_methods import METHODS, R2MU_DEFAULT_MODEL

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
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to write <method>/results.json files (e.g. artifacts/cmi)")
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
