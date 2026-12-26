"""Compute preprocessing conditional mutual information I_prep = I(S; f_S(X) | X)."""

from collections import Counter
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


def compute_i_prep(
    datasets: Sequence[Iterable[Any]],
    funcs: Sequence[Callable[[Any], Any]],
    *,
    max_samples: int | None = None,
    seed: int = 42,
    base: float = 2.0,
) -> float:
    """Compute I_prep = I(S; f_S(X) | X) over the union of unprocessed datasets.

    Args:
        datasets: Unprocessed datasets D~_1, ..., D~_K.
        funcs: Deterministic preprocessing callbacks f_1, ..., f_K.
        max_samples: Optional uniform subsample size over the union D~.
        seed: Random seed used when subsampling D~.
        base: Logarithm base (2.0 for bits, math.e for nats).
    """
    if not funcs:
        raise ValueError("funcs must be non-empty")
    if len(datasets) != len(funcs):
        raise ValueError(
            f"Expected one dataset per function, got {len(datasets)} datasets and {len(funcs)} funcs"
        )

    # Deduplicated union D~ = D~_1 U ... U D~_K (preserving insertion order)
    seen = set()
    examples = []
    for ds in datasets:
        for x in ds:
            key = _make_hashable(x)
            if key not in seen:
                seen.add(key)
                examples.append(x)

    if not examples:
        raise ValueError("Union of datasets is empty")

    if max_samples is not None and max_samples < len(examples):
        examples = random.Random(seed).sample(examples, max_samples)

    k = len(funcs)
    p_x = 1.0 / len(examples)
    i_prep = 0.0
    for x in examples:
        counts = Counter(_make_hashable(fn(x)) for fn in funcs)
        h_x = 0.0
        for c in counts.values():
            p_y_given_x = c / k
            h_x -= p_y_given_x * math.log(p_y_given_x, base)
        i_prep += p_x * h_x

    return i_prep
