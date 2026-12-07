import torch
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


def layerwise_ce(hidden_states, labels, project_to_logits):
    """Return causal-language-model CE after projecting each hidden state."""
    def token_ce(logits):
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous().to(logits.device)
        return torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

    return torch.stack(
        [token_ce(project_to_logits(hidden_state)) for hidden_state in hidden_states]
    )


class BalancedSampler(Sampler):
    """Visit one index from each source at a time.

    ``BalancedSampler([0, 3], [1, 2, 4])`` yields ``0, 1, 3, 2``, and
    ``BalancedSampler([0], [1], [2])`` yields ``0, 1, 2``, stopping when the
    shortest source is exhausted.
    """

    def __init__(self, *sample_ids):
        if len(sample_ids) < 2:
            raise ValueError("BalancedSampler requires at least two sources")
        self.sample_ids = sample_ids

    def __iter__(self):
        for group in zip(*self.sample_ids):
            yield from group

    def __len__(self):
        return len(self.sample_ids) * min(len(ids) for ids in self.sample_ids)


class ParamVec(dict):
    """A model-sized vector stored as ``{param_name: tensor}``.

    Treats all parameters (or their gradients) as one flat vector without
    flattening: each tensor stays on the GPU that owns its layer, and every op
    loops over tensors one at a time.

    Memory: ``dot``/``norm`` return scalars; ``grad``/``lincomb``/``clone``
    allocate one new full-size vector; methods ending in ``_`` work in place.
    """

    @classmethod
    def from_model(cls, model):
        """Live trainable parameters (not copies): in-place ops edit the model."""
        return cls((k, p) for k, p in model.named_parameters() if p.requires_grad)

    @classmethod
    def grad(cls, loss, params):
        """d(loss)/d(params) without touching ``param.grad``; unused -> zeros."""
        gs = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
        return cls(
            (k, torch.zeros_like(p) if g is None else g.detach())
            for (k, p), g in zip(params.items(), gs)
        )

    @staticmethod
    def _on(s, t):
        """Match scalar ``s`` to ``t``'s device and dtype.

        Device: CUDA devices cannot be mixed, even for 0-dim tensors.
        Dtype: a 0-dim bf16 tensor times an fp32 scalar would promote to fp32.
        Floats pass through unchanged.
        """
        return s.to(device=t.device, dtype=t.dtype) if torch.is_tensor(s) else s

    def dot(self, other):
        """Global dot product, summed in >=FP32 per device; only scalars cross GPUs."""
        parts = {}
        for k, v in self.items():
            low_precision = v.dtype in (torch.float16, torch.bfloat16)
            value = (v * other[k]).sum(dtype=torch.float32 if low_precision else None)
            parts[v.device] = parts[v.device] + value if v.device in parts else value
        out = None
        for value in parts.values():
            out = value if out is None else out + value.to(out.device)
        if out is None:
            raise ValueError("ParamVec.dot requires a nonempty vector")
        return out

    def norm(self):
        return self.dot(self).sqrt()

    def frac_zero(self):
        """Fraction of exactly-zero entries, ignoring the embedding (rows of
        tokens absent from the batch always get zero gradient)."""
        kept = [v for k, v in self.items() if "embed_tokens" not in k]
        return sum((v == 0).sum().item() for v in kept) / sum(v.numel() for v in kept)

    @classmethod
    def lincomb(cls, *terms):
        """``a*x + b*y + ...`` from ``lincomb((a, x), (b, y), ...)``.

        Built tensor by tensor, so intermediates never span the whole model.
        """
        (a0, x0), *rest = terms
        out = cls()
        for k, v in x0.items():
            t = v * cls._on(a0, v)
            for a, x in rest:
                t.add_(x[k] * cls._on(a, x[k]))
            out[k] = t
        return out

    def clone(self):
        return ParamVec((k, v.detach().clone()) for k, v in self.items())

    def map(self, fn, *others):
        """Apply ``fn(v, o1[k], ...)`` to each entry, returning a new ``ParamVec``."""
        return ParamVec((k, fn(v, *(o[k] for o in others))) for k, v in self.items())

    # In place. no_grad: parameters requiring grad cannot be edited otherwise.

    @torch.no_grad()
    def add_(self, other):
        for k, v in self.items():
            v.add_(other[k])
        return self

    @torch.no_grad()
    def sub_(self, other):
        for k, v in self.items():
            v.sub_(other[k])
        return self

    @torch.no_grad()
    def div_(self, s):
        for v in self.values():
            v.div_(self._on(s, v))
        return self

    @torch.no_grad()
    def copy_(self, other):
        for k, v in self.items():
            v.copy_(other[k])
        return self


def get_adamw_update(param, grad, optimizer):
    """Unscaled AdamW descent direction ``(theta_prev - theta_next) / lr`` in >=FP32."""
    if hasattr(optimizer, "optimizer"):
        optimizer = optimizer.optimizer
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError(f"Expected torch.optim.AdamW, got {type(optimizer).__name__}")
    group = next(
        g for g in optimizer.param_groups if any(p is param for p in g["params"])
    )
    beta1, beta2 = group["betas"]
    eps, wd = group["eps"], group["weight_decay"]
    state = optimizer.state.get(param, {})
    step = int(state.get("step", 0)) + 1
    dtype = (
        torch.float32
        if param.dtype in (torch.float16, torch.bfloat16)
        else param.dtype
    )
    g = grad.to(dtype)
    m_prev = state["exp_avg"].to(dtype) if "exp_avg" in state else 0.0
    v_prev = state["exp_avg_sq"].to(dtype) if "exp_avg_sq" in state else 0.0
    m_hat = (beta1 * m_prev + (1.0 - beta1) * g) / (1.0 - beta1**step)
    v_hat = (beta2 * v_prev + (1.0 - beta2) * g.square()) / (1.0 - beta2**step)
    return m_hat / (v_hat.sqrt() + eps) + wd * param.detach().to(dtype)
