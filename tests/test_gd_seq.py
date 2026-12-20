"""CPU unit tests for SequentialGDTrainer."""

import importlib
from pathlib import Path
import sys
import types

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).parents[1]


@pytest.fixture
def ul_gd(monkeypatch):
    class BaseTrainer:
        def __init__(self, model=None, args=None, **kwargs):
            self.model = model
            self.args = args or types.SimpleNamespace(gradient_accumulation_steps=1)
            self.state = types.SimpleNamespace(global_step=0)
            self.model_accepts_loss_kwargs = True
            self.logged = []

        def log(self, values):
            self.logged.append(values)

    for name in ["axolotl", "axolotl.core", "axolotl.core.trainers", "axolotl.core.trainers.base"]:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["axolotl.core.trainers.base"].AxolotlTrainer = BaseTrainer
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    names = ["trainers", "trainers.ul_gd", "trainers.utils"]
    previous = {name: sys.modules.pop(name, None) for name in names}
    try:
        yield importlib.import_module("trainers.ul_gd")
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w = torch.nn.Parameter(torch.randn(4, 3, generator=g, dtype=torch.float64))

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = input_ids @ self.w
        return types.SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits, labels))


def make_inputs(seed=1, n=8):
    g = torch.Generator().manual_seed(seed)
    return {
        "input_ids": torch.randn(n, 4, generator=g, dtype=torch.float64),
        "attention_mask": torch.ones(n, 4, dtype=torch.long),
        "labels": torch.randint(0, 3, (n,), generator=g),
        "source_id": torch.tensor([0, 1] * (n // 2)),
    }


def split_sources(inputs):
    fields = ("input_ids", "attention_mask", "labels")
    x_forget = {k: inputs[k][inputs["source_id"] == 0] for k in fields}
    x_retain = {k: inputs[k][inputs["source_id"] == 1] for k in fields}
    return x_forget, x_retain


def test_validation_rejects_invalid_schedule(ul_gd):
    with pytest.raises(ValueError, match="non-negative integer"):
        ul_gd.SequentialGDTrainer(model=TinyModel(), retain_steps=-1, forget_steps=1)
    with pytest.raises(ValueError, match="non-negative integer"):
        ul_gd.SequentialGDTrainer(model=TinyModel(), retain_steps=True, forget_steps=1)
    with pytest.raises(ValueError, match="both be 0"):
        ul_gd.SequentialGDTrainer(model=TinyModel(), retain_steps=3, forget_steps=0)
    with pytest.raises(ValueError, match="start_with"):
        ul_gd.SequentialGDTrainer(
            model=TinyModel(), retain_steps=2, forget_steps=2, start_with="other"
        )


def test_joint_mode_matches_gd_trainer(ul_gd):
    model = TinyModel()
    inputs = make_inputs()
    x_forget, x_retain = split_sources(inputs)

    trainer = ul_gd.SequentialGDTrainer(
        model=model,
        coeff_forget=0.5,
        coeff_retain=1.5,
        retain_steps=0,
        forget_steps=0,
    )
    assert trainer.model_accepts_loss_kwargs is False
    loss = trainer.compute_loss(model, inputs)

    expected = -0.5 * model(**x_forget).loss.float() + 1.5 * model(**x_retain).loss.float()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    assert trainer.phase_state == {"term": "joint", "steps_in_phase": 0, "steps_until_switch": None}
    assert len(trainer.logged) == 1
    assert trainer.logged[0]["phase"] == -1.0
    assert trainer.logged[0]["loss_forget"] == pytest.approx(model(**x_forget).loss.item(), rel=1e-6)
    assert trainer.logged[0]["loss_retain"] == pytest.approx(model(**x_retain).loss.item(), rel=1e-6)


def test_sequential_schedule_and_phase_state_across_grad_accum(ul_gd):
    model = TinyModel()
    args = types.SimpleNamespace(gradient_accumulation_steps=10)
    trainer = ul_gd.SequentialGDTrainer(
        model=model,
        args=args,
        coeff_forget=0.7,
        coeff_retain=1.2,
        retain_steps=3,
        forget_steps=3,
        start_with="retain",
    )

    expected_phases = [
        ("retain", 0, 3),
        ("retain", 1, 2),
        ("retain", 2, 1),
        ("forget", 0, 3),
        ("forget", 1, 2),
        ("forget", 2, 1),
        ("retain", 0, 3),
    ]
    for step, (term, in_phase, until_switch) in enumerate(expected_phases):
        trainer.state.global_step = step
        expected_vals = []
        for mb in range(10):
            inputs = make_inputs(seed=step * 100 + mb)
            x_forget, x_retain = split_sources(inputs)
            loss = trainer.compute_loss(model, inputs)
            assert trainer.phase_state == {
                "term": term,
                "steps_in_phase": in_phase,
                "steps_until_switch": until_switch,
            }
            if term == "retain":
                raw = model(**x_retain).loss.float()
                assert loss.item() == pytest.approx((1.2 * raw).item(), rel=1e-6)
                expected_vals.append(raw.item())
            else:
                raw = model(**x_forget).loss.float()
                assert loss.item() == pytest.approx((-0.7 * raw).item(), rel=1e-6)
                expected_vals.append(raw.item())

        # Logged exactly once per optimizer step (after all 10 micro-batches).
        assert len(trainer.logged) == step + 1
        key = "loss_retain" if term == "retain" else "loss_forget"
        assert trainer.logged[-1][key] == pytest.approx(sum(expected_vals) / 10, rel=1e-6)
        assert trainer.logged[-1]["phase"] == (0.0 if term == "retain" else 1.0)


def test_sequential_start_with_forget_and_asymmetric_blocks(ul_gd):
    trainer = ul_gd.SequentialGDTrainer(
        model=TinyModel(), retain_steps=1, forget_steps=2, start_with="forget"
    )
    got = [trainer.active_phase(s)["term"] for s in range(6)]
    assert got == ["forget", "forget", "retain", "forget", "forget", "retain"]
