import importlib
from pathlib import Path
import sys
import types

import pytest


torch = pytest.importorskip("torch")
ROOT = Path(__file__).parents[1]


@pytest.fixture
def modules(monkeypatch):
    class BaseTrainer:
        def __init__(self, model=None, **kwargs):
            self.model = model
            self.logged = []

        def log(self, values):
            self.logged.append(values)

    for name in ["axolotl", "axolotl.core", "axolotl.core.trainers", "axolotl.core.trainers.base"]:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["axolotl.core.trainers.base"].AxolotlTrainer = BaseTrainer
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    names = ["trainers", "trainers.tr_seam", "trainers.utils"]
    previous = {name: sys.modules.pop(name, None) for name in names}
    try:
        yield importlib.import_module("trainers.tr_seam"), importlib.import_module("trainers.utils")
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class TinyModel(torch.nn.Module):
    """Two-layer net, so the CE Hessian is not trivial."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w1 = torch.nn.Parameter(torch.randn(4, 6, generator=g, dtype=torch.float64))
        self.w2 = torch.nn.Parameter(torch.randn(6, 3, generator=g, dtype=torch.float64))
        self.unused = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
        self.frozen = torch.nn.Parameter(torch.ones(1, dtype=torch.float64), requires_grad=False)
        self.config = types.SimpleNamespace(to_dict=lambda: {"attention_dropout": 0.0})

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = torch.tanh(input_ids @ self.w1) @ self.w2
        return types.SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits, labels))


def make_inputs(n=8):
    g = torch.Generator().manual_seed(1)
    return {
        "input_ids": torch.randn(n, 4, generator=g, dtype=torch.float64),
        "attention_mask": torch.ones(n, 4, dtype=torch.long),
        "labels": torch.randint(0, 3, (n,), generator=g),
        "source_id": torch.tensor([0, 1] * (n // 2)),
    }


def split(inputs):
    fields = ("input_ids", "attention_mask", "labels")
    return [{k: inputs[k][inputs["source_id"] == s] for k in fields} for s in (0, 1)]


def exact_cos(model, x_a, x_b):
    params = [p for p in model.parameters() if p.requires_grad]
    ga = torch.autograd.grad(model(**x_a).loss, params, create_graph=True, allow_unused=True)
    gb = torch.autograd.grad(model(**x_b).loss, params, create_graph=True, allow_unused=True)
    ga = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(ga, params)])
    gb = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(gb, params)])
    return ga @ gb / (ga.norm() * gb.norm())


def test_cosim_of_batch_grads_value_and_gradient_match_exact(modules):
    tr_seam, utils = modules
    model = TinyModel()
    x_a, x_b = split(make_inputs())
    before = utils.ParamVec.from_model(model).clone()

    loss = tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(model, x_a, x_b, eps=1e-6)
    params = [p for p in model.parameters() if p.requires_grad]
    approx = torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])

    expected = exact_cos(model, x_a, x_b)
    exact = torch.cat([
        (g if g is not None else torch.zeros_like(p)).flatten()
        for g, p in zip(torch.autograd.grad(expected, params, allow_unused=True), params)
    ])

    assert loss.item() == pytest.approx(expected.item(), rel=1e-10)
    assert ((approx - exact).norm() / exact.norm()).item() < 1e-3
    # The finite-difference shifts must leave the weights exactly as they were.
    for name, p in utils.ParamVec.from_model(model).items():
        assert torch.equal(p, before[name])


def test_cosim_of_batch_grads_loss_only_is_detached(modules):
    tr_seam, _ = modules
    model = TinyModel()
    x_a, x_b = split(make_inputs())
    cos = tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(model, x_a, x_b, compute_loss_only=True)
    assert not cos.requires_grad
    assert cos.item() == pytest.approx(exact_cos(model, x_a, x_b).item(), rel=1e-10)


def test_cosim_of_batch_grads_rejects_zero_gradients(modules):
    tr_seam, _ = modules

    class ZeroModel(TinyModel):
        def forward(self, input_ids, attention_mask=None, labels=None):
            return types.SimpleNamespace(loss=(self.w1.sum() + self.w2.sum()) * 0)

    model = ZeroModel()
    x_a, x_b = split(make_inputs())
    with pytest.raises(RuntimeError, match="nonzero batch gradients"):
        tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(
            model, x_a, x_b
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cosim_of_batch_grads_rejects_low_precision_parameters(modules, dtype):
    tr_seam, _ = modules
    model = TinyModel().to(dtype)
    x_a, x_b = split(make_inputs())
    for batch in (x_a, x_b):
        batch["input_ids"] = batch["input_ids"].to(dtype)

    with pytest.raises(RuntimeError, match="FP32 trainable parameters"):
        tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(
            model, x_a, x_b
        )


def test_defence_trainer_combines_three_terms(modules):
    tr_seam, _ = modules
    model = TinyModel()
    inputs = make_inputs()
    x_f, x_r = split(inputs)
    trainer = tr_seam.SEAMDefenceTrainer(
        model=model, source_id_forget=0, source_id_retain=1,
        coeff_retain=0.5, coeff_forget=2.0, coeff_sd=0.3, eps_finite_diff=1e-6,
    )
    params = [p for p in model.parameters() if p.requires_grad]

    loss = trainer.compute_loss(model, inputs)
    got = torch.autograd.grad(loss, params, allow_unused=True)

    expected = (
        0.5 * model(**x_r).loss - 2.0 * model(**x_f).loss + 0.3 * exact_cos(model, x_f, x_r)
    )
    want = torch.autograd.grad(expected, params, allow_unused=True)
    for g, w, p in zip(got, want, params):
        g = torch.zeros_like(p) if g is None else g
        w = torch.zeros_like(p) if w is None else w
        assert torch.allclose(g, w, rtol=1e-3, atol=1e-6)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-10)
    assert set(trainer.logged[-1]) == {"loss_retain", "loss_forget", "cosim_of_batch_grads"}
