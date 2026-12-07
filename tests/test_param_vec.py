import importlib
from pathlib import Path
import sys

import pytest


torch = pytest.importorskip("torch")
ROOT = Path(__file__).parents[1]


@pytest.fixture
def ParamVec(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    names = ["trainers", "trainers.utils"]
    previous = {name: sys.modules.pop(name, None) for name in names}
    try:
        yield importlib.import_module("trainers.utils").ParamVec
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def flat(vec):
    return torch.cat([v.flatten() for v in vec.values()])


def make(ParamVec, seed, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return ParamVec(
        w=torch.randn(3, 4, generator=g, dtype=dtype),
        b=torch.randn(4, generator=g, dtype=dtype),
        s=torch.randn((), generator=g, dtype=dtype),  # 0-dim parameter
    )


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w1 = torch.nn.Parameter(torch.randn(4, 6, generator=g, dtype=torch.float64))
        self.w2 = torch.nn.Parameter(torch.randn(6, 3, generator=g, dtype=torch.float64))
        self.unused = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
        self.frozen = torch.nn.Parameter(torch.ones(1, dtype=torch.float64), requires_grad=False)

    def loss(self, seed=1):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(5, 4, generator=g, dtype=torch.float64)
        y = torch.randint(0, 3, (5,), generator=g)
        return torch.nn.functional.cross_entropy(torch.tanh(x @ self.w1) @ self.w2, y)


# Constructors


def test_from_model_returns_live_trainable_parameters(ParamVec):
    model = TinyModel()
    params = ParamVec.from_model(model)
    assert isinstance(params, ParamVec)
    assert list(params) == ["w1", "w2", "unused"]  # frozen excluded, order kept
    assert all(params[k] is getattr(model, k) for k in params)  # no copies


def test_grad_matches_autograd_and_leaves_dot_grad_untouched(ParamVec):
    model = TinyModel()
    params = ParamVec.from_model(model)
    g = ParamVec.grad(model.loss(), params)

    w1, w2 = torch.autograd.grad(model.loss(), (model.w1, model.w2))
    assert isinstance(g, ParamVec) and list(g) == list(params)
    torch.testing.assert_close(g["w1"], w1)
    torch.testing.assert_close(g["w2"], w2)
    assert torch.equal(g["unused"], torch.zeros_like(model.unused))  # unused -> zeros
    assert all(not v.requires_grad for v in g.values())  # detached
    assert all(p.grad is None for p in model.parameters())


# Reductions


def test_dot_and_norm_match_flattened_vectors(ParamVec):
    a, b = make(ParamVec, 0), make(ParamVec, 1)
    torch.testing.assert_close(a.dot(b), flat(a) @ flat(b))
    torch.testing.assert_close(a.norm(), flat(a).norm())
    assert a.dot(b).dim() == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dot_accumulates_low_precision_in_fp32(ParamVec, dtype):
    # 4096 ones: exact in fp32, but bf16 cannot represent every partial sum.
    v = ParamVec(x=torch.ones(4096, dtype=dtype), y=torch.ones(4096, dtype=dtype))
    assert v.dot(v).dtype == torch.float32
    assert v.dot(v).item() == 8192


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dot_keeps_full_precision_dtypes(ParamVec, dtype):
    v = make(ParamVec, 0, dtype=dtype)
    assert v.dot(v).dtype == dtype


def test_dot_of_empty_vector_raises(ParamVec):
    with pytest.raises(ValueError):
        ParamVec().dot(ParamVec())


# Allocating ops


def test_lincomb_matches_flat_arithmetic(ParamVec):
    a, b, c = make(ParamVec, 0), make(ParamVec, 1), make(ParamVec, 2)
    out = ParamVec.lincomb((2.0, a), (torch.tensor(-3.0, dtype=torch.float64), b), (0.5, c))
    assert isinstance(out, ParamVec) and list(out) == list(a)
    torch.testing.assert_close(flat(out), 2 * flat(a) - 3 * flat(b) + 0.5 * flat(c))
    torch.testing.assert_close(flat(ParamVec.lincomb((4.0, a))), 4 * flat(a))


def test_lincomb_does_not_modify_or_alias_inputs(ParamVec):
    a, b = make(ParamVec, 0), make(ParamVec, 1)
    a0, b0 = flat(a).clone(), flat(b).clone()
    out = ParamVec.lincomb((1.0, a), (1.0, b))
    torch.testing.assert_close(flat(a), a0)
    torch.testing.assert_close(flat(b), b0)
    assert all(out[k].data_ptr() != a[k].data_ptr() for k in a)


def test_lincomb_keeps_low_precision_dtype_with_fp32_scalar(ParamVec):
    v = make(ParamVec, 0, dtype=torch.bfloat16)
    out = ParamVec.lincomb((torch.tensor(0.5), v), (torch.tensor(2.0), v))
    assert all(t.dtype == torch.bfloat16 for t in out.values())  # no silent fp32 copy


def test_clone_is_independent_and_detached(ParamVec):
    model = TinyModel()
    params = ParamVec.from_model(model)
    copy = params.clone()
    assert all(not v.requires_grad for v in copy.values())
    with torch.no_grad():
        model.w1.add_(1.0)
    assert not torch.equal(copy["w1"], model.w1)


# In-place ops


def test_in_place_ops_reuse_storage_and_return_self(ParamVec):
    a, b = make(ParamVec, 0), make(ParamVec, 1)
    a0, b0 = flat(a).clone(), flat(b).clone()
    ptrs = {k: v.data_ptr() for k, v in a.items()}

    assert a.add_(b) is a
    torch.testing.assert_close(flat(a), a0 + b0)
    assert a.sub_(b) is a
    torch.testing.assert_close(flat(a), a0)
    assert a.div_(torch.tensor(4.0, dtype=torch.float64)) is a
    torch.testing.assert_close(flat(a), a0 / 4)
    assert a.div_(0.5) is a
    torch.testing.assert_close(flat(a), a0 / 2)
    assert a.copy_(b) is a
    torch.testing.assert_close(flat(a), b0)

    assert {k: v.data_ptr() for k, v in a.items()} == ptrs  # never reallocated
    torch.testing.assert_close(flat(b), b0)  # the other operand is untouched


def test_in_place_ops_chain(ParamVec):
    a, b = make(ParamVec, 0), make(ParamVec, 1)
    expected = (flat(a) - flat(b)) / 2
    a.sub_(b).div_(2.0)
    torch.testing.assert_close(flat(a), expected)


def test_in_place_ops_edit_live_parameters_without_autograd(ParamVec):
    model = TinyModel()
    params = ParamVec.from_model(model)
    saved = params.clone()
    shift = ParamVec.lincomb((1e-3, ParamVec.grad(model.loss(), params)))

    params.add_(shift)  # would raise without no_grad: leaf requires grad
    assert not torch.equal(model.w1, saved["w1"])
    assert all(p.requires_grad and p.grad_fn is None for p in params.values())

    params.copy_(saved)
    assert all(torch.equal(params[k], saved[k]) for k in params)


# Devices


def test_on_matches_device_and_dtype_and_passes_floats_through(ParamVec):
    t = torch.zeros(2, dtype=torch.bfloat16)
    assert ParamVec._on(0.5, t) == 0.5
    s = ParamVec._on(torch.tensor(3.0, dtype=torch.float32), t)
    assert s.device == t.device and s.dtype == torch.bfloat16


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_ops_work_across_two_gpus(ParamVec):
    def split(vec):
        return ParamVec(
            (k, v.to(f"cuda:{i % 2}")) for i, (k, v) in enumerate(vec.items())
        )

    a, b = make(ParamVec, 0), make(ParamVec, 1)
    ga, gb = split(a), split(b)
    torch.testing.assert_close(ga.dot(gb).cpu(), a.dot(b))

    n = ga.norm()  # scalar lives on one GPU, tensors on both
    out = ParamVec.lincomb((1.0 / n, ga), (-n, gb))
    torch.testing.assert_close(flat(out).cpu(), flat(a) / a.norm() - a.norm() * flat(b))
    assert all(out[k].device == ga[k].device for k in ga)

    ga.div_(n).sub_(gb)
    torch.testing.assert_close(flat(ga).cpu(), flat(a) / a.norm() - flat(b))


def test_map_and_get_adamw_update_match_real_adamw_step(ParamVec):
    get_adamw_update = importlib.import_module("trainers.utils").get_adamw_update

    for betas in [(0.9, 0.999), (0.0, 0.0)]:
        model = TinyModel()
        lr = 1e-3
        optimizer = torch.optim.AdamW(
            [
                {"params": [model.w1], "weight_decay": 0.01},
                {"params": [model.w2, model.unused], "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            eps=1e-8,
        )
        params = ParamVec.from_model(model)

        for step_idx in range(3):
            grads = ParamVec.grad(model.loss(seed=step_idx + 1), params)
            predicted = grads.map(lambda g, p: get_adamw_update(p, g, optimizer), params)

            # Verify optimizer state was not mutated.
            if step_idx == 0:
                assert len(optimizer.state) == 0
            else:
                assert int(optimizer.state[model.w1]["step"]) == step_idx

            before = params.clone()
            optimizer.zero_grad()
            model.loss(seed=step_idx + 1).backward()
            optimizer.step()
            actual = ParamVec((k, (before[k] - params[k]) / lr) for k in params)

            torch.testing.assert_close(flat(predicted), flat(actual), rtol=1e-6, atol=1e-6)
