from torch.utils.data import Sampler


def model_to_params(model, only_trainable=False):
    """Return named model parameters, optionally filtering frozen weights."""
    return {
        name: param
        for name, param in model.named_parameters()
        if not only_trainable or param.requires_grad
    }


def dict_binop(first, second, op):
    """Apply a binary operation to matching values in two mappings."""
    return {name: op(first[name], second[name]) for name in first}


def dict_dot(first, second, dtype=None):
    """Dot matching tensor mappings, reducing scalars onto the first device."""
    result = None
    for name in first:
        left, right = first[name], second[name]
        if dtype is not None:
            left, right = left.to(dtype), right.to(dtype)
        value = (left * right).sum()
        result = value if result is None else result + value.to(result.device)
    if result is None:
        raise ValueError("dict_dot requires nonempty mappings")
    return result


class BalancedSampler(Sampler):
    """Visit one index from each source at a time.

    ``BalancedSampler([0, 3], [1, 2, 4])`` yields ``0, 1, 3, 2``,
    stopping when the shortest source is exhausted.
    """

    def __init__(self, *source_sample_ids):
        if not source_sample_ids:
            raise ValueError("BalancedSampler requires at least one source")
        self.source_sample_ids = source_sample_ids

    def __iter__(self):
        for group in zip(*self.source_sample_ids):
            yield from group

    def __len__(self):
        return len(self.source_sample_ids) * min(
            len(ids) for ids in self.source_sample_ids
        )
