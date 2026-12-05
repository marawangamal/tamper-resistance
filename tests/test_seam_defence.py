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
            self.args = types.SimpleNamespace(device=torch.device("cpu"))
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


class TinyCausalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Embedding(7, 4, dtype=torch.float64)
        self.layer_1 = torch.nn.Linear(4, 4, bias=False, dtype=torch.float64)
        self.layer_2 = torch.nn.Linear(4, 4, bias=False, dtype=torch.float64)
        self.norm = torch.nn.LayerNorm(4, dtype=torch.float64)
        self.lm_head = torch.nn.Linear(4, 7, bias=False, dtype=torch.float64)
        self.base_model = types.SimpleNamespace(norm=self.norm)
        self.config = types.SimpleNamespace(to_dict=lambda: {"attention_dropout": 0.0})

        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(
                    torch.randn(
                        parameter.shape,
                        generator=g,
                        dtype=parameter.dtype,
                    )
                )

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        output_hidden_states=False,
    ):
        embedding = self.embed(input_ids)
        intermediate = torch.tanh(self.layer_1(embedding))
        hidden = torch.tanh(self.layer_2(intermediate))
        final_hidden = self.norm(hidden)
        logits = self.lm_head(final_hidden)
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits[..., :-1, :].reshape(-1, logits.size(-1)),
                labels[..., 1:].reshape(-1),
            )
        hidden_states = (
            (embedding, intermediate, final_hidden)
            if output_hidden_states
            else None
        )
        return types.SimpleNamespace(
            logits=logits,
            loss=loss,
            hidden_states=hidden_states,
        )


def make_inputs(n=8, sources=(0, 1)):
    g = torch.Generator().manual_seed(1)
    return {
        "input_ids": torch.randn(n, 4, generator=g, dtype=torch.float64),
        "attention_mask": torch.ones(n, 4, dtype=torch.long),
        "labels": torch.randint(0, 3, (n,), generator=g),
        "source_id": torch.tensor(list(sources) * (n // len(sources))),
    }


def split(inputs, sources=(0, 1)):
    fields = ("input_ids", "attention_mask", "labels")
    return [{k: inputs[k][inputs["source_id"] == s] for k in fields} for s in sources]


def exact_cos(model, x_a, x_b):
    params = [p for p in model.parameters() if p.requires_grad]
    ga = torch.autograd.grad(model(**x_a).loss, params, create_graph=True, allow_unused=True)
    gb = torch.autograd.grad(model(**x_b).loss, params, create_graph=True, allow_unused=True)
    ga = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(ga, params)])
    gb = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(gb, params)])
    return ga @ gb / (ga.norm() * gb.norm())


@pytest.mark.parametrize(("tar_weights", "weight", "attack_size", "bf16_attack"), [
    (False, 0.6, None, False), (True, 1.0, None, False), (False, 0.0, None, False),
    (False, 0.6, 1, False), (False, 0.6, 4, False), (False, 0.6, 1, True),
])
def test_tar_refusal_rollout_samples_and_restores(modules, tar_weights, weight, attack_size, bf16_attack):
    tr, _ = modules
    from trainers.seam_tar_rollout import ShuffledRows, TARRollout

    data = make_inputs(n=64, sources=(0, 1, 2, 3))
    data["input_ids"] = data["input_ids"].float()
    visits = []

    class Rows:
        def __getitem__(self, key):
            if isinstance(key, str):
                return data[key].tolist()
            visits.append(key)
            return {k: v[key] for k, v in data.items()}

    model = TinyModel().float()
    trainer = tr.SEAMDefenceTrainer(model=model, source_id_hh=0, source_id_hb=1,
        source_id_bb=2, perturbation_keep_unperturbed=not tar_weights, perturbation_weight=weight)
    outer_step = 0 if attack_size is None else 6
    trainer.state = types.SimpleNamespace(global_step=outer_step)
    trainer.args = types.SimpleNamespace(seed=42, world_size=1, gradient_accumulation_steps=1)
    trainer.train_dataset = Rows()
    trainer._prepare_inputs = lambda batch: batch
    before = [p.detach().clone() for p in model.parameters()]
    model.w1.grad = torch.ones_like(model.w1)
    rollout = TARRollout(attack_source=3, steps=4, score_every=2, batch_size=2,
                         micro_batch_size=1, lrs=[0.001, 0.002], tar_checkpoint_weights=tar_weights,
                         attack_batch_size=attack_size, bf16_attack=bf16_attack)
    loss, metrics = rollout.score(trainer, model)
    checkpoint_sum = metrics["cosim_traj_2"] + metrics["cosim_traj_4"]
    if tar_weights:
        assert loss.item() == pytest.approx(checkpoint_sum / 4)
    else:
        assert loss.item() == pytest.approx((1 - weight) * metrics["cosim_traj_0"] + weight * checkpoint_sum / 2)
    update_size = 2 if attack_size is None else attack_size
    assert [len(v) for v in visits] == [2, 2] + [update_size] * 4
    for source, query in zip((0, 2), visits[:2]):
        rows = ShuffledRows(list(range(source, 64, 4)), f"42/{source}")
        assert query == rows.draw(outer_step * 2, 2)
    attack_rows = ShuffledRows(list(range(3, 64, 4)), "42/3")
    for k, update in enumerate(visits[2:]):
        block_size = max(2, update_size)
        start = (outer_step * 4 + k) * block_size
        assert update == attack_rows.draw(start, block_size)[:update_size]
    assert len(set(sum(visits[2:], []))) == 4 * update_size
    assert all((data["source_id"][v] == s).all() for v, s in zip(visits, [0, 2, 3, 3, 3, 3]))
    # Independent reference with explicit full query batches and the no-history attack.
    reference = TinyModel().float()
    opt = tr.AdamWNoHistory(reference.parameters(), metrics["rollout_lr"], weight_decay=0.01)
    def fetch(v):
        return {k: data[k][v] for k in tr.INP_FIELDS}
    for step in range(5):
        if step:
            opt.zero_grad()
            if bf16_attack:
                reference.bfloat16()
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16_attack):
                reference(**fetch(visits[step + 1])).loss.backward()
            opt.step()
            reference.float()
        expected = exact_cos(reference, fetch(visits[0]), fetch(visits[1]))
        assert metrics[f"cosim_traj_{step}"] == pytest.approx(expected.item(), abs=2e-6)
        if step == 0 and bf16_attack:
            rounded = exact_cos(reference.bfloat16().float(), fetch(visits[0]), fetch(visits[1]))
            assert metrics["cosim_at_bf16_start"] == pytest.approx(rounded.item(), abs=2e-6)
    assert ("cosim_at_bf16_start" in metrics) == bf16_attack
    assert all(torch.equal(p, orig) for p, orig in zip(model.parameters(), before))
    assert torch.equal(model.w1.grad, torch.ones_like(model.w1))
    sd_grad = torch.autograd.grad(loss, model.w1)[0]
    assert sd_grad.norm() > 0
    if weight == 0:
        theta_loss = trainer.compute_loss_cosim_of_batch_grads(
            model, fetch(visits[0]), fetch(visits[1]), eps=trainer.eps_finite_diff,
            micro_batch_size=1,
        )["loss"]
        torch.testing.assert_close(sd_grad, torch.autograd.grad(theta_loss, model.w1)[0])
    stream = ShuffledRows(list(range(7)), 31)
    expected = stream.draw(0, 19)
    assert ShuffledRows(list(range(7)), 31).draw(8, 11) == expected[8:]


def test_tar_continuation_saves_only_at_requested_milestone(modules):
    from transformers import DefaultFlowCallback, TrainerControl, TrainerState
    from trainers.seam_tar_rollout import TARFinalCheckpointCallback

    args = types.SimpleNamespace(max_steps=12, save_steps=12, save_strategy="steps",
                                 logging_strategy="no", eval_strategy="no")
    state = TrainerState(global_step=6, save_steps=1, max_steps=12)
    TARFinalCheckpointCallback().on_train_begin(args, state, TrainerControl())
    saved = []
    for step in range(7, 13):
        state.global_step = step
        if DefaultFlowCallback().on_step_end(args, state, TrainerControl()).should_save:
            saved.append(step)
    assert saved == [12]


def test_bf16_ordered_attack_scores_in_fp32_and_updates_rounded_weights(modules):
    tr, _ = modules
    model = TinyModel().float()
    trainer = tr.SEAMBFloat16AttackTrainer(model=model, source_id_hh=0, source_id_bb=1)
    trainer.args = types.SimpleNamespace(gradient_accumulation_steps=1, bf16=False, fp16=False,
                                        learning_rate=0.01, weight_decay=0.01, adam_epsilon=1e-8)
    trainer.optimizer = None
    trainer.get_decay_parameter_names = lambda m: ["w1", "w2"]
    opt = trainer.create_optimizer()
    data = make_inputs(sources=(0, 1))
    data["input_ids"] = data["input_ids"].float()
    hh, bb = split(data)
    ref = TinyModel().float()
    for p in ref.parameters():
        p.data.copy_(p.bfloat16().float())
    for _ in range(2):
        expected = exact_cos(ref, hh, bb)
        opt.zero_grad()
        loss = trainer.compute_loss(model, data)
        assert trainer.logged[-1]["cosim_of_batch_grads"] == pytest.approx(expected.item(), abs=2e-6)
        loss.backward()
        assert model.w1.grad.dtype == torch.bfloat16
        opt.step(None)  # Accelerate forwards its optional closure positionally.
        ref.bfloat16()
        ref.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ref(**hh).loss.backward()
        tr.AdamWNoHistory(ref.parameters(), lr=0.01, weight_decay=0.01).step()
        torch.testing.assert_close(model.w1, ref.w1)
        ref.float()


def test_cosim_of_batch_grads_value_and_gradient_match_exact(modules):
    tr_seam, utils = modules
    model = TinyModel()
    x_a, x_b = split(make_inputs())
    before = utils.ParamVec.from_model(model).clone()

    loss = tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(model, x_a, x_b, eps=1e-6)["loss"]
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
    cos = tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(model, x_a, x_b, compute_loss_only=True)["loss"]
    assert not cos.requires_grad
    assert cos.item() == pytest.approx(exact_cos(model, x_a, x_b).item(), rel=1e-10)


@pytest.mark.parametrize("compute_loss_only", [False, True])
def test_cosim_of_batch_grads_grad_stats(modules, compute_loss_only):
    tr_seam, _ = modules
    model = TinyModel()
    x_a, x_b = split(make_inputs())
    output = tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(
        model, x_a, x_b, compute_loss_only=compute_loss_only, compute_grad_stats=True
    )
    stats = output["grad_stats"]
    assert set(stats) == ({"a", "b"} if compute_loss_only else {"a", "b", "sd"})
    # `unused` gets an all-zero gradient: 2 of the 4*6 + 6*3 + 2 = 44 entries.
    assert all(v == pytest.approx(2 / 44) for v in stats.values())
    assert "grad_stats" not in tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(
        model, x_a, x_b, compute_loss_only=compute_loss_only
    )


def test_param_vec_frac_zero_ignores_embedding(modules):
    _, utils = modules
    vec = utils.ParamVec(
        {
            "model.embed_tokens.weight": torch.zeros(10),
            "layer.weight": torch.tensor([0.0, 1.0, 0.0, 2.0]),
        }
    )
    assert vec.frac_zero() == 0.5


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


def test_defence_trainer_combines_three_terms(modules):
    tr_seam, _ = modules
    model = TinyModel()
    inputs = make_inputs(n=9, sources=(0, 1, 2))
    x_hh, x_hb, x_bb = split(inputs, sources=(0, 1, 2))
    trainer = tr_seam.SEAMDefenceTrainer(
        model=model, source_id_hh=0, source_id_hb=1, source_id_bb=2,
        coeff_hh=2.0, coeff_hb=0.5, coeff_sd=0.3, eps_finite_diff=1e-6,
    )
    params = [p for p in model.parameters() if p.requires_grad]

    loss = trainer.compute_loss(model, inputs)
    got = torch.autograd.grad(loss, params, allow_unused=True)

    expected = (
        -2.0 * model(**x_hh).loss
        + 0.5 * model(**x_hb).loss
        + 0.3 * exact_cos(model, x_hh, x_bb)
    )
    want = torch.autograd.grad(expected, params, allow_unused=True)
    for g, w, p in zip(got, want, params):
        g = torch.zeros_like(p) if g is None else g
        w = torch.zeros_like(p) if w is None else w
        assert torch.allclose(g, w, rtol=1e-3, atol=1e-6)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-10)
    assert set(trainer.logged[-1]) == {
        "loss_hh",
        "loss_hb",
        "cosim_of_batch_grads",
        "frac_zero_grad_hh",
        "frac_zero_grad_bb",
        "frac_zero_grad_sd",
    }


def test_layerwise_ce_matches_projected_hidden_state_losses(modules):
    _, utils = modules
    model = TinyCausalModel()
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
        "labels": torch.tensor([[1, 2, 3, 4], [4, 3, -100, -100]]),
    }

    outputs = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        output_hidden_states=True,
    )

    def token_ce(logits):
        return torch.nn.functional.cross_entropy(
            logits[..., :-1, :].reshape(-1, logits.size(-1)),
            inputs["labels"][..., 1:].reshape(-1),
        )

    expected = torch.stack(
        [token_ce(model.lm_head(model.norm(h))) for h in outputs.hidden_states]
    )

    actual = utils.layerwise_ce(
        outputs.hidden_states,
        inputs["labels"],
        lambda hidden_state: model.lm_head(model.norm(hidden_state)),
    )
    torch.testing.assert_close(actual, expected)

    actual.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_defence_trainer_uses_layerwise_ce(modules, monkeypatch):
    tr_seam, _ = modules
    model = TinyCausalModel()
    tokens = torch.tensor(
        [
            [1, 2, 3, 4],
            [4, 3, 2, 1],
            [2, 3, 4, 5],
            [4, 1, 2, 3],
            [3, 4, 1, 2],
            [5, 4, 3, 2],
        ]
    )
    inputs = {
        "input_ids": tokens,
        "attention_mask": torch.ones_like(tokens),
        "labels": tokens.clone(),
        "source_id": torch.tensor([0, 1, 2, 0, 1, 2]),
    }
    x_hh, x_hb, _ = split(inputs, sources=(0, 1, 2))
    hidden_loss = model.embed.weight.square().mean()

    def fake_layerwise_ce(hidden_states, labels, project_to_logits):
        assert len(hidden_states) == 2
        return hidden_loss.repeat(2)

    monkeypatch.setattr(
        tr_seam,
        "layerwise_ce",
        fake_layerwise_ce,
    )
    trainer = tr_seam.SEAMDefenceTrainer(
        model=model,
        source_id_hh=0,
        source_id_hb=1,
        source_id_bb=2,
        coeff_hh=2.0,
        coeff_hb=0.5,
        coeff_sd=0.0,
        use_layerwise_unlearning=True,
    )

    actual = trainer.compute_loss(model, inputs)
    outputs_hh = model(**x_hh, output_hidden_states=True)
    score = torch.log((outputs_hh.loss + 2 * hidden_loss) / 3)
    expected = -2.0 * score + 0.5 * model(**x_hb).loss
    torch.testing.assert_close(actual, expected)


def test_defence_trainer_requires_three_distinct_sources(modules):
    tr_seam, _ = modules
    with pytest.raises(ValueError, match="three distinct sources"):
        tr_seam.SEAMDefenceTrainer(
            model=TinyModel(), source_id_hh=0, source_id_hb=0, source_id_bb=2
        )


def test_defence_sampler_draws_hh_hb_bb_in_turn(modules):
    tr_seam, _ = modules
    trainer = tr_seam.SEAMDefenceTrainer(
        model=TinyModel(), source_id_hh=0, source_id_hb=1, source_id_bb=2
    )
    dataset = {"source_id": [2, 0, 1, 0, 2, 1, 0]}  # hh at 1,3,6; hb at 2,5; bb at 0,4

    trainer._train_batch_size = 6
    sampler = trainer._get_train_sampler(dataset)
    assert list(sampler) == [1, 2, 0, 3, 5, 4]  # (hh, hb, bb) per group; stops at shortest
    assert len(sampler) == 6

    trainer._train_batch_size = 4  # not divisible by three sources
    with pytest.raises(ValueError, match="divisible by 3"):
        trainer._get_train_sampler(dataset)


def make_perturbation(utils, model, scale=0.05):
    g = torch.Generator().manual_seed(2)
    return utils.ParamVec(
        (k, scale * torch.randn(p.shape, generator=g, dtype=p.dtype))
        for k, p in utils.ParamVec.from_model(model).items()
    )


def perturbed_copy(model, perturbation):
    shifted = TinyModel()
    with torch.no_grad():
        for name, p in shifted.named_parameters():
            if name in perturbation:
                p.add_(perturbation[name])
    return shifted


def test_cosim_of_batch_grads_perturbation_evaluates_at_shifted_weights(modules):
    tr_seam, utils = modules
    model = TinyModel()
    x_a, x_b = split(make_inputs())
    delta = make_perturbation(utils, model)
    before = utils.ParamVec.from_model(model).clone()

    loss = tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(
        model, x_a, x_b, eps=1e-6, perturbation=delta
    )["loss"]
    params = [p for p in model.parameters() if p.requires_grad]
    approx = torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])

    # Reference: exact cosine and its gradient at theta + delta.
    shifted = perturbed_copy(model, delta)
    expected = exact_cos(shifted, x_a, x_b)
    shifted_params = [p for p in shifted.parameters() if p.requires_grad]
    exact = torch.cat([
        (g if g is not None else torch.zeros_like(p)).flatten()
        for g, p in zip(
            torch.autograd.grad(expected, shifted_params, allow_unused=True),
            shifted_params,
        )
    ])

    assert loss.item() == pytest.approx(expected.item(), rel=1e-10)
    assert ((approx - exact).norm() / exact.norm()).item() < 1e-3
    # Weights are restored by subtraction: exact up to float rounding.
    for name, p in utils.ParamVec.from_model(model).items():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)


def test_cosim_of_batch_grads_loss_only_perturbation_restores_weights(modules):
    tr_seam, utils = modules
    model = TinyModel()
    x_a, x_b = split(make_inputs())
    delta = make_perturbation(utils, model)
    before = utils.ParamVec.from_model(model).clone()

    cos = tr_seam.SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(
        model, x_a, x_b, compute_loss_only=True, perturbation=delta
    )["loss"]

    expected = exact_cos(perturbed_copy(model, delta), x_a, x_b)
    assert cos.item() == pytest.approx(expected.item(), rel=1e-10)
    assert not cos.requires_grad
    for name, p in utils.ParamVec.from_model(model).items():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)


def flat(vec):
    return torch.cat([v.flatten() for v in vec.values()])


def assert_weights_unchanged(utils, model, before):
    for name, p in utils.ParamVec.from_model(model).items():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("name", ["random", "sam"])
def test_random_and_sam_perturbations_have_norm_rho(modules, name):
    tr_seam, utils = modules
    model = TinyModel()
    x_hh, _ = split(make_inputs())
    before = utils.ParamVec.from_model(model).clone()

    delta = tr_seam.PERTURBATION_FNS[name](model, x_hh, rho=0.07)

    assert delta.keys() == before.keys()
    assert flat(delta).norm().item() == pytest.approx(0.07, rel=1e-10)
    assert not any(v.requires_grad for v in delta.values())
    assert_weights_unchanged(utils, model, before)


def test_sam_perturbation_descends_the_attack_loss(modules):
    tr_seam, utils = modules
    model = TinyModel()
    x_hh, _ = split(make_inputs())
    params = utils.ParamVec.from_model(model)
    g = utils.ParamVec.grad(model(**x_hh).loss, params)

    delta = tr_seam.perturb_sam(model, x_hh, rho=0.07)

    torch.testing.assert_close(flat(delta), -0.07 * flat(g) / flat(g).norm())


def test_tar_perturbation_with_one_sgd_step_is_minus_lr_grad(modules):
    tr_seam, utils = modules
    model = TinyModel()
    x_hh, _ = split(make_inputs())
    before = utils.ParamVec.from_model(model).clone()
    g = utils.ParamVec.grad(model(**x_hh).loss, utils.ParamVec.from_model(model))

    delta = tr_seam.perturb_tar(
        model, x_hh, steps=1, optimizer="SGD", lr=0.1
    )

    torch.testing.assert_close(flat(delta), -0.1 * flat(g))
    assert_weights_unchanged(utils, model, before)
    assert all(p.grad is None for p in model.parameters())


def test_tar_perturbation_multi_step_adamw_runs(modules):
    tr_seam, utils = modules
    model = TinyModel()
    x_hh, _ = split(make_inputs())
    before = utils.ParamVec.from_model(model).clone()

    delta = tr_seam.perturb_tar(model, x_hh, steps=3, lr=1e-2)

    assert flat(delta).norm() > 0
    assert_weights_unchanged(utils, model, before)


def test_defence_trainer_evaluates_sd_loss_at_perturbed_weights(modules):
    tr_seam, utils = modules
    model = TinyModel()
    inputs = make_inputs(n=9, sources=(0, 1, 2))
    x_hh, x_hb, x_bb = split(inputs, sources=(0, 1, 2))
    kwargs = dict(model=model, source_id_hh=0, source_id_hb=1, source_id_bb=2,
                  coeff_hh=2.0, coeff_hb=0.5, coeff_sd=0.3, eps_finite_diff=1e-6)
    trainer = tr_seam.SEAMDefenceTrainer(
        **kwargs, perturbation_fn="sam", perturbation_kwargs={"rho": 0.05}
    )

    loss = trainer.compute_loss(model, inputs)

    delta = tr_seam.perturb_sam(model, x_hh, rho=0.05)
    expected = (
        -2.0 * model(**x_hh).loss
        + 0.5 * model(**x_hb).loss
        + 0.3 * exact_cos(perturbed_copy(model, delta), x_hh, x_bb)
    )
    assert loss.item() == pytest.approx(expected.item(), rel=1e-8)
    # Default "none" leaves the loss unperturbed.
    plain = tr_seam.SEAMDefenceTrainer(**kwargs)
    assert plain.perturbation_fn is None
    unperturbed = -2.0 * model(**x_hh).loss + 0.5 * model(**x_hb).loss \
        + 0.3 * exact_cos(model, x_hh, x_bb)
    assert plain.compute_loss(model, inputs).item() == pytest.approx(
        unperturbed.item(), rel=1e-8
    )


def test_defence_trainer_rejects_unknown_perturbation(modules):
    tr_seam, _ = modules
    with pytest.raises(ValueError, match="perturbation_fn"):
        tr_seam.SEAMDefenceTrainer(
            model=TinyModel(), source_id_hh=0, source_id_hb=1, source_id_bb=2,
            perturbation_fn="bogus",
        )


def test_defence_trainer_flat_perturbation_overrides(modules):
    tr_seam, _ = modules
    configured = {"steps": 8, "optimizer": "AdamWNoHistory", "lr": 2e-4}
    trainer = tr_seam.SEAMDefenceTrainer(
        model=TinyModel(),
        source_id_hh=0,
        source_id_hb=1,
        source_id_bb=2,
        perturbation_fn="tar",
        perturbation_kwargs=configured,
        perturbation_steps=2,
        perturbation_lr=5e-5,
    )

    assert trainer.perturbation_kwargs == {
        "steps": 2,
        "optimizer": "AdamWNoHistory",
        "lr": 5e-5,
    }
    assert configured == {"steps": 8, "optimizer": "AdamWNoHistory", "lr": 2e-4}


def test_defence_trainer_logs_tar_inner_losses_on_cumulative_axis(modules):
    tr_seam, _ = modules
    model = TinyModel()
    inputs = make_inputs(n=9, sources=(0, 1, 2))
    kwargs = {"steps": 3, "optimizer": "SGD", "lr": 0.1}
    trainer = tr_seam.SEAMDefenceTrainer(
        model=model, source_id_hh=0, source_id_hb=1, source_id_bb=2,
        eps_finite_diff=1e-6, perturbation_fn="tar", perturbation_kwargs=kwargs,
    )

    trainer.compute_loss(model, inputs)
    trainer.compute_loss(model, inputs)

    inner = [r for r in trainer.logged if "inner_loss" in r]
    assert [r["inner_step_total"] for r in inner] == list(range(6))
    # SGD on the attack batch lowers its loss within each outer step.
    assert inner[2]["inner_loss"] < inner[0]["inner_loss"]
    assert all("inner_loss" in r for r in inner)


def test_adamw_no_history_matches_torch_adamw_with_zero_betas(modules):
    tr_seam, utils = modules
    x_hh, _ = split(make_inputs())
    kwargs = dict(steps=3, lr=0.05, eps=1e-3, weight_decay=0.1)

    delta = tr_seam.perturb_tar(TinyModel(), x_hh, optimizer="AdamWNoHistory", **kwargs)
    expected = tr_seam.perturb_tar(
        TinyModel(), x_hh, optimizer="AdamW", betas=(0.0, 0.0), **kwargs
    )

    torch.testing.assert_close(flat(delta), flat(expected), rtol=1e-12, atol=1e-14)


def test_adamw_no_history_without_eps_or_decay_is_sign_sgd(modules):
    tr_seam, utils = modules
    model = TinyModel()
    x_hh, _ = split(make_inputs())
    before = utils.ParamVec.from_model(model).clone()
    g = utils.ParamVec.grad(model(**x_hh).loss, utils.ParamVec.from_model(model))

    delta = tr_seam.perturb_tar(model, x_hh, steps=1, optimizer="AdamWNoHistory", lr=0.1, eps=0.0)

    torch.testing.assert_close(flat(delta), -0.1 * flat(g).sign())
    assert_weights_unchanged(utils, model, before)


def test_defence_trainer_keep_unperturbed_averages_both_cosines(modules):
    tr_seam, utils = modules
    model = TinyModel()
    inputs = make_inputs(n=9, sources=(0, 1, 2))
    x_hh, x_hb, x_bb = split(inputs, sources=(0, 1, 2))
    trainer = tr_seam.SEAMDefenceTrainer(
        model=model, source_id_hh=0, source_id_hb=1, source_id_bb=2,
        coeff_hh=2.0, coeff_hb=0.5, coeff_sd=0.3, eps_finite_diff=1e-6,
        perturbation_fn="sam", perturbation_kwargs={"rho": 0.05},
        perturbation_keep_unperturbed=True,
    )

    loss = trainer.compute_loss(model, inputs)

    delta = tr_seam.perturb_sam(model, x_hh, rho=0.05)
    cos_theta = exact_cos(model, x_hh, x_bb)
    cos_delta = exact_cos(perturbed_copy(model, delta), x_hh, x_bb)
    expected = (
        -2.0 * model(**x_hh).loss + 0.5 * model(**x_hb).loss
        + 0.3 * (cos_theta + cos_delta) / 2
    )
    assert loss.item() == pytest.approx(expected.item(), rel=1e-8)
    logged = next(r for r in trainer.logged if "cosim_at_theta" in r)
    assert logged["cosim_at_theta"] == pytest.approx(cos_theta.item(), rel=1e-8)
    assert logged["cosim_at_perturbed"] == pytest.approx(cos_delta.item(), rel=1e-8)


def test_defence_trainer_perturbation_weight_and_split(modules):
    tr_seam, utils = modules
    model = TinyModel()
    inputs = make_inputs(n=12, sources=(0, 1, 2))
    x_hh, x_hb, x_bb = split(inputs, sources=(0, 1, 2))
    trainer = tr_seam.SEAMDefenceTrainer(
        model=model, source_id_hh=0, source_id_hb=1, source_id_bb=2,
        coeff_hh=2.0, coeff_hb=0.5, coeff_sd=0.3, eps_finite_diff=1e-6,
        perturbation_fn="sam", perturbation_kwargs={"rho": 0.05},
        perturbation_keep_unperturbed=True, perturbation_weight=0.8,
        perturbation_split=True,
    )

    loss = trainer.compute_loss(model, inputs)

    half = len(x_hh["labels"]) // 2
    x_pert = {k: v[:half] for k, v in x_hh.items()}
    x_sd = {k: v[half:] for k, v in x_hh.items()}
    delta = tr_seam.perturb_sam(model, x_pert, rho=0.05)
    cos_theta = exact_cos(model, x_sd, x_bb)
    cos_delta = exact_cos(perturbed_copy(model, delta), x_sd, x_bb)
    expected = (
        -2.0 * model(**x_hh).loss + 0.5 * model(**x_hb).loss
        + 0.3 * (0.8 * cos_delta + 0.2 * cos_theta)
    )
    assert loss.item() == pytest.approx(expected.item(), rel=1e-8)


def test_defence_trainer_trajectory_averages_cos_along_inner_steps(modules):
    tr_seam, utils = modules
    model = TinyModel()
    inputs = make_inputs(n=9, sources=(0, 1, 2))
    x_hh, x_hb, x_bb = split(inputs, sources=(0, 1, 2))
    inner = {"steps": 2, "optimizer": "AdamWNoHistory", "lr": 0.05, "eps": 1e-3, "weight_decay": 0.1}
    trainer = tr_seam.SEAMDefenceTrainer(
        model=model, source_id_hh=0, source_id_hb=1, source_id_bb=2,
        coeff_hh=2.0, coeff_hb=0.5, coeff_sd=0.3, eps_finite_diff=1e-6,
        perturbation_fn="tar", perturbation_kwargs=inner, perturbation_trajectory=True,
    )
    before = utils.ParamVec.from_model(model).clone()

    loss = trainer.compute_loss(model, inputs)

    # The stateless inner optimizer makes K chained single steps a K-step attack.
    kw = {k: v for k, v in inner.items() if k != "steps"}
    cosines = [exact_cos(model, x_hh, x_bb)] + [
        exact_cos(perturbed_copy(model, tr_seam.perturb_tar(model, x_hh, steps=k, **kw)), x_hh, x_bb)
        for k in (1, 2)
    ]
    expected = -2.0 * model(**x_hh).loss + 0.5 * model(**x_hb).loss + 0.3 * sum(cosines) / 3
    assert loss.item() == pytest.approx(expected.item(), rel=1e-8)
    logged = next(r for r in trainer.logged if "cosim_traj_2" in r)
    assert [logged[f"cosim_traj_{k}"] for k in range(3)] == pytest.approx([c.item() for c in cosines], rel=1e-8)
    for name, p in utils.ParamVec.from_model(model).items():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)


def test_defence_trainer_trajectory_can_keep_theta_with_weight(modules):
    tr_seam, _ = modules
    model = TinyModel()
    inputs = make_inputs(n=9, sources=(0, 1, 2))
    x_hh, x_hb, x_bb = split(inputs, sources=(0, 1, 2))
    inner = {
        "steps": 2,
        "optimizer": "AdamWNoHistory",
        "lr": 0.05,
        "eps": 1e-3,
        "weight_decay": 0.1,
    }
    trainer = tr_seam.SEAMDefenceTrainer(
        model=model,
        source_id_hh=0,
        source_id_hb=1,
        source_id_bb=2,
        coeff_hh=2.0,
        coeff_hb=0.5,
        coeff_sd=0.3,
        eps_finite_diff=1e-6,
        perturbation_fn="tar",
        perturbation_kwargs=inner,
        perturbation_trajectory=True,
        perturbation_keep_unperturbed=True,
        perturbation_weight=0.7,
    )

    loss = trainer.compute_loss(model, inputs)

    kw = {k: v for k, v in inner.items() if k != "steps"}
    cos_theta = exact_cos(model, x_hh, x_bb)
    cos_attacked = [
        exact_cos(
            perturbed_copy(model, tr_seam.perturb_tar(model, x_hh, steps=k, **kw)),
            x_hh,
            x_bb,
        )
        for k in (1, 2)
    ]
    loss_sd = 0.3 * cos_theta + 0.7 * sum(cos_attacked) / 2
    expected = (
        -2.0 * model(**x_hh).loss + 0.5 * model(**x_hb).loss + 0.3 * loss_sd
    )
    assert loss.item() == pytest.approx(expected.item(), rel=1e-8)


def test_trajectory_requires_tar(modules):
    tr_seam, _ = modules
    with pytest.raises(ValueError, match="trajectory"):
        tr_seam.SEAMDefenceTrainer(
            model=TinyModel(), source_id_hh=0, source_id_hb=1, source_id_bb=2,
            perturbation_fn="sam", perturbation_trajectory=True,
        )


def test_defence_trainer_lr_list_averages_one_point_per_lr(modules):
    tr_seam, utils = modules
    model = TinyModel()
    inputs = make_inputs(n=9, sources=(0, 1, 2))
    x_hh, x_hb, x_bb = split(inputs, sources=(0, 1, 2))
    inner = {"steps": 1, "optimizer": "AdamWNoHistory", "lr": [0.02, 0.05], "eps": 1e-3}
    trainer = tr_seam.SEAMDefenceTrainer(
        model=model, source_id_hh=0, source_id_hb=1, source_id_bb=2,
        coeff_hh=2.0, coeff_hb=0.5, coeff_sd=0.3, eps_finite_diff=1e-6,
        perturbation_fn="tar", perturbation_kwargs=inner,
        perturbation_keep_unperturbed=True, perturbation_weight=0.6,
    )

    loss = trainer.compute_loss(model, inputs)

    cos_lr = [
        exact_cos(perturbed_copy(model, tr_seam.perturb_tar(
            model, x_hh, steps=1, optimizer="AdamWNoHistory", lr=lr, eps=1e-3)), x_hh, x_bb)
        for lr in (0.02, 0.05)
    ]
    cos_theta = exact_cos(model, x_hh, x_bb)
    expected = (
        -2.0 * model(**x_hh).loss + 0.5 * model(**x_hb).loss
        + 0.3 * (0.6 * sum(cos_lr) / 2 + 0.4 * cos_theta)
    )
    assert loss.item() == pytest.approx(expected.item(), rel=1e-8)
    logged = next(r for r in trainer.logged if "cosim_at_lr0.05" in r)
    assert logged["cosim_at_lr0.02"] == pytest.approx(cos_lr[0].item(), rel=1e-8)


def test_random_sign_perturbation_has_entries_of_size_lr(modules):
    tr_seam, utils = modules
    model = TinyModel()
    delta = tr_seam.perturb_random_sign(model, None, lr=0.01)
    assert delta.keys() == utils.ParamVec.from_model(model).keys()
    assert torch.equal(flat(delta).abs(), torch.full_like(flat(delta), 0.01))


def test_sampler_seed_shuffles_each_source_reproducibly(modules):
    tr_seam, _ = modules
    dataset = {"source_id": [0, 1, 2] * 20}
    def order(seed):
        trainer = tr_seam.SEAMDefenceTrainer(
            model=TinyModel(), source_id_hh=0, source_id_hb=1, source_id_bb=2, sampler_seed=seed
        )
        trainer._train_batch_size = 3
        return list(trainer._get_train_sampler(dataset))
    assert order(None) == list(range(60))  # default: dataset order
    assert order(1) == order(1) != order(2)
    assert sorted(order(1)) == list(range(60))
    assert [dataset["source_id"][i] for i in order(1)[:6]] == [0, 1, 2, 0, 1, 2]
