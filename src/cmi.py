"""Compute preprocessing conditional mutual information I_prep = I(S; f_S(X) | X)."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
import math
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
    k: int,
    i_prep_bits: float,
    *,
    n_union: int,
    n_evaluated: int,
    limit: int | None,
    max_samples: int | None,
    seed: int,
    representation: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a uniform JSON-serializable CMI result record."""
    max_bits = math.log2(k)
    return {
        "method": method,
        "display_name": display_name,
        "k": k,
        "i_prep_bits": i_prep_bits,
        "max_bits": max_bits,
        "normalized_pct": 100.0 * i_prep_bits / max_bits if max_bits > 0 else 0.0,
        "n_union": n_union,
        "n_evaluated": n_evaluated,
        "limit": limit,
        "max_samples": max_samples,
        "seed": seed,
        "representation": representation,
        "metadata": metadata or {},
    }
