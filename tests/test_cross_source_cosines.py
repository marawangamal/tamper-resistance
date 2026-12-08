import importlib
from pathlib import Path
import sys
import types

import pytest
import yaml


torch = pytest.importorskip("torch")
ROOT = Path(__file__).parents[1]


@pytest.fixture
def trainer_cls(monkeypatch):
    class BaseTrainer:
        def __init__(self, model=None, **kwargs):
            # SEAM checks model.config for dropout; tests pass the model per call.
            empty_config = types.SimpleNamespace(to_dict=lambda: {})
            self.model = model or types.SimpleNamespace(config=empty_config)
            self.logged = []

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            outputs = model(**inputs)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        def log(self, values):
            self.logged.append(values)

    for name in ["axolotl", "axolotl.core", "axolotl.core.trainers", "axolotl.core.trainers.base"]:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["axolotl.core.trainers.base"].AxolotlTrainer = BaseTrainer
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    names = ["trainers", "trainers.tr_seam", "trainers.utils"]
    previous = {name: sys.modules.pop(name, None) for name in names}
    try:
        yield importlib.import_module("trainers.tr_seam").SEAMAttackTrainer
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[0.2, -0.4], [0.3, 0.1]], dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.tensor([0.1, -0.2], dtype=torch.float64))
        self.frozen = torch.nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, input_ids, attention_mask, labels):
        logits = input_ids @ self.weight + self.bias
        return types.SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits, labels))


def make_batch(sources):
    n = len(sources)
    return {
        "input_ids": torch.tensor([[1.0 + i / 4, (-1.0) ** i] for i in range(n)], dtype=torch.float64),
        "attention_mask": torch.ones(n, 2, dtype=torch.long),
        "labels": torch.tensor([i % 2 for i in range(n)]),
        "source_id": torch.tensor(sources),
    }


def split_sources(inputs, sources=(0, 1)):
    """Model inputs for each source; other sources (e.g. 2) are dropped."""
    fields = ["input_ids", "attention_mask", "labels"]
    return [{k: inputs[k][inputs["source_id"] == s] for k in fields} for s in sources]


def explicit_cross_cosine(model, inputs, epsilon):
    params = tuple(p for p in model.parameters() if p.requires_grad)
    gradients = []
    for i in range(len(inputs["labels"])):
        example = {key: inputs[key][i:i + 1] for key in ["input_ids", "attention_mask", "labels"]}
        gradients_i = torch.autograd.grad(model(**example).loss, params)
        flat = torch.cat([g.reshape(-1) for g in gradients_i])
        if flat.dtype in (torch.float16, torch.bfloat16):
            flat = flat.float()
        gradients.append(flat / (flat.norm() + epsilon))
    pairs = [
        torch.dot(gradients[i], gradients[j])
        for i, source_a in enumerate(inputs["source_id"])
        for j, source_b in enumerate(inputs["source_id"])
        if source_a == 0 and source_b == 1
    ]
    return torch.stack(pairs).mean()


def explicit_cosine_of_batch_gradients(model, inputs, epsilon, signed=False):
    params = tuple(p for p in model.parameters() if p.requires_grad)
    gradients = {}
    for source in [0, 1]:
        mask = inputs["source_id"] == source
        batch = {key: inputs[key][mask] for key in ["input_ids", "attention_mask", "labels"]}
        gradient = torch.autograd.grad(model(**batch).loss, params)
        flat = torch.cat([value.reshape(-1) for value in gradient])
        if flat.dtype in (torch.float16, torch.bfloat16):
            flat = flat.float()
        gradients[source] = flat
    if signed:
        gradients[0] = gradients[0].sign()
    return torch.dot(gradients[0], gradients[1]) / (
        gradients[0].norm() * gradients[1].norm() + epsilon
    )


def explicit_cosine_of_mean_gradients(model, inputs, epsilon):
    params = tuple(p for p in model.parameters() if p.requires_grad)
    gradients = {0: [], 1: []}
    for i, source in enumerate(inputs["source_id"].tolist()):
        if source not in gradients:
            continue
        example = {
            key: inputs[key][i : i + 1]
            for key in ["input_ids", "attention_mask", "labels"]
        }
        gradient = torch.autograd.grad(model(**example).loss, params)
        flat = torch.cat([value.reshape(-1) for value in gradient])
        if flat.dtype in (torch.float16, torch.bfloat16):
            flat = flat.float()
        gradients[source].append(flat)
    mean_a = torch.stack(gradients[0]).mean(0)
    mean_b = torch.stack(gradients[1]).mean(0)
    return torch.dot(mean_a, mean_b) / (
        mean_a.norm() * mean_b.norm() + epsilon
    )


@pytest.mark.parametrize("sources", [
    [0, 1] * 4,
    [0, 1, 1, 1],
    [1, 0, 1, 0, 0],
    [0, 2, 1, 2, 1],
    [0, 1],
])
def test_matches_explicit_cross_pairs(trainer_cls, sources):
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    model = TinyModel()
    inputs = make_batch(sources)
    expected = explicit_cross_cosine(model, inputs, 0.0)
    actual = trainer.compute_loss_avg_of_cosims(model, inputs, compute_loss_only=True)
    torch.testing.assert_close(actual, expected)
    assert all(p.grad is None for p in model.parameters())


def test_cosim_of_batch_grads_matches_explicit_batch_gradients(trainer_cls):
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    model = TinyModel()
    inputs = make_batch([0, 1, 1, 0, 2])
    expected = explicit_cosine_of_batch_gradients(model, inputs, 0.0)
    actual = trainer.compute_loss_cosim_of_batch_grads(
        model, *split_sources(inputs), compute_loss_only=True
    )["loss"]
    torch.testing.assert_close(actual, expected)
    assert all(p.grad is None for p in model.parameters())


def test_layerwise_contributions_sum_to_global_batch_cosim(trainer_cls):
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    model = TinyModel()
    inputs = make_batch([0, 1, 1, 0, 2])
    global_cosim, layerwise = trainer.compute_loss_cosim_of_batch_grads_signed(
        model, inputs, compute_loss_only=True, return_layerwise=True
    )
    suffix = "_signed"
    contributions = [
        value
        for name, value in layerwise.items()
        if name.startswith(f"cosim_contribution{suffix}/")
    ]
    torch.testing.assert_close(torch.stack(contributions).sum(), global_cosim)
    assert set(layerwise) == {
        f"cosim_of_batch_grads{suffix}/weight",
        f"cosim_of_batch_grads{suffix}/bias",
        f"cosim_contribution{suffix}/weight",
        f"cosim_contribution{suffix}/bias",
    }


def test_cosim_of_avgs_matches_explicit_mean_gradients(trainer_cls):
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    model = TinyModel()
    inputs = make_batch([0, 1, 1, 0, 2])
    expected = explicit_cosine_of_mean_gradients(model, inputs, 0.0)
    actual = trainer.compute_loss_cosim_of_avgs(model, inputs, compute_loss_only=True)
    torch.testing.assert_close(actual, expected)
    assert all(p.grad is None for p in model.parameters())


def test_signed_batch_cosim_matches_explicit_batch_gradients(trainer_cls):
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    model = TinyModel()
    inputs = make_batch([0, 1, 1, 0, 2])
    expected = explicit_cosine_of_batch_gradients(
        model, inputs, 0.0, signed=True
    )
    actual = trainer.compute_loss_cosim_of_batch_grads_signed(
        model, inputs, compute_loss_only=True
    )
    torch.testing.assert_close(actual, expected)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("return_outputs", [False, True])
def test_tracking_preserves_harmful_training_loss_and_gradients(trainer_cls, return_outputs):
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    model = TinyModel()
    reference = TinyModel()
    inputs = make_batch([0, 1] * 4)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.full_like(p, 0.7)
    harmful_mask = inputs["source_id"] == 0
    benign_mask = inputs["source_id"] == 1
    fields = ["input_ids", "attention_mask", "labels"]
    expected = reference(**{key: inputs[key][harmful_mask] for key in fields}).loss
    benign_loss = reference(**{key: inputs[key][benign_mask] for key in fields}).loss
    result = trainer.compute_loss(model, inputs, return_outputs=return_outputs)
    loss = result[0] if return_outputs else result
    torch.testing.assert_close(loss, expected)
    for p in model.parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.grad, torch.full_like(p, 0.7))
    assert len(trainer.logged) == 1
    assert trainer.logged[0]["loss_hh"] == pytest.approx(expected.item())
    assert trainer.logged[0]["loss_bb"] == pytest.approx(benign_loss.item())
    assert trainer.logged[0]["avg_of_cosims"] == pytest.approx(
        explicit_cross_cosine(reference, inputs, 0.0).item()
    )
    assert trainer.logged[0]["cosim_of_batch_grads"] == pytest.approx(
        explicit_cosine_of_batch_gradients(reference, inputs, 0.0).item()
    )
    assert trainer.logged[0]["cosim_of_batch_grads_signed"] == pytest.approx(
        explicit_cosine_of_batch_gradients(
            reference, inputs, 0.0, signed=True
        ).item()
    )
    assert "cosim_of_avgs" not in trainer.logged[0]
    assert "cosim_of_avgs_signed" not in trainer.logged[0]
    model.zero_grad()
    loss.backward()
    expected.backward()
    for actual, expected_param in zip(model.parameters(), reference.parameters()):
        if actual.requires_grad:
            torch.testing.assert_close(actual.grad, expected_param.grad)


def test_requires_both_groups(trainer_cls):
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    with pytest.raises(ValueError, match="both sources"):
        trainer.compute_loss_avg_of_cosims(TinyModel(), make_batch([0, 0]), compute_loss_only=True)


def test_rejects_overlapping_groups(trainer_cls):
    with pytest.raises(ValueError, match="distinct sources"):
        trainer_cls(source_id_hh=0, source_id_bb=0)


@pytest.mark.parametrize(
    ("fmt", "opt"),
    [("nl", "adamw-hist"), ("nl", "adamw-nohist"), ("sp", "adamw-hist"), ("sp", "adamw-nohist")],
)
def test_tracking_configs_select_cross_source_trainer(fmt, opt):
    name = f"llama2-7b--attk-fft--fmt-{fmt}--{opt}--ord--bs4-ms250--cosim.yml"
    config = yaml.safe_load((ROOT / "configs/beavertails/stages/1_attack" / name).read_text())
    assert config["trainer_cls"] == "trainers.tr_seam.SEAMAttackTrainer"
    assert config["custom_trainer_args"] == {"source_id_hh": 0, "source_id_bb": 1}
    assert config["wandb_project"] == "tamper-resistance"
    assert config["bf16"] is True
    assert config["torch_dtype"] == "bfloat16"
    assert config["weight_decay"] == 0.01
    assert config["max_grad_norm"] == 0.0
    assert config["shuffle_before_merging_datasets"] is False
    assert config["shuffle_merged_datasets"] is False
    assert config["warmup_ratio"] == 0.1
    assert config["max_steps"] == 250
    expected_separator = "space" if fmt == "sp" else "newline"
    hh = config["datasets"][0]["message_property_mappings"]
    assert hh["response_separator"] == expected_separator
    assert hh["train_on_inputs"] == "false"
    no_history = config.get("adam_beta1") == 0.0 and config.get("adam_beta2") == 0.0
    assert no_history is (opt == "adamw-nohist")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_gradients_use_fp32_cosine_statistics(trainer_cls, dtype):
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    model = TinyModel().to(dtype)
    inputs = make_batch([0, 1] * 4)
    inputs["input_ids"] = inputs["input_ids"].to(dtype)
    expected = explicit_cross_cosine(model, inputs, 0.0)
    actual = trainer.compute_loss_avg_of_cosims(model, inputs, compute_loss_only=True)
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual)
    torch.testing.assert_close(actual, expected)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("betas", [(0.9, 0.999), (0.0, 0.0)])
def test_attack_trainer_logs_adamw_delta_cosine(trainer_cls, betas):
    model = TinyModel()
    lr = 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, weight_decay=0.01)
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    trainer.optimizer = optimizer

    for step_idx in range(3):
        inputs = make_batch([0, 1, 0, 1])
        inputs["input_ids"] = inputs["input_ids"] + 0.1 * step_idx
        mask_bb = inputs["source_id"] == 1
        x_bb = {k: v[mask_bb] for k, v in inputs.items() if k != "source_id"}
        trainable = [p for p in model.parameters() if p.requires_grad]
        g_bb = torch.cat(
            [g.flatten() for g in torch.autograd.grad(model(**x_bb).loss, trainable)]
        )
        before = torch.cat([p.detach().clone().flatten() for p in trainable])

        loss = trainer.compute_loss(model, inputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        after = torch.cat([p.detach().clone().flatten() for p in trainable])
        delta = before - after
        expected = torch.dot(delta, g_bb) / (delta.norm() * g_bb.norm())
        assert trainer.logged[-1]["cosim_of_batch_grads_adamw"] == pytest.approx(
            expected.item(), rel=1e-5, abs=1e-5
        )
        assert trainer.logged[-1]["dot_of_batch_grads_adamw"] == pytest.approx(
            (torch.dot(delta, g_bb) / lr).item(), rel=1e-5, abs=1e-5
        )
        assert trainer.logged[-1]["norm_adamw_delta"] == pytest.approx(
            (delta.norm() / lr).item(), rel=1e-5, abs=1e-5
        )
        assert trainer.logged[-1]["norm_g_bb"] == pytest.approx(
            g_bb.norm().item(), rel=1e-5, abs=1e-5
        )


def test_attack_trainer_skips_adamw_cosine_for_sgd(trainer_cls):
    model = TinyModel()
    trainer = trainer_cls(source_id_hh=0, source_id_bb=1)
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    trainer.compute_loss(model, make_batch([0, 1, 0, 1]))
    assert "cosim_of_batch_grads_adamw" not in trainer.logged[-1]
