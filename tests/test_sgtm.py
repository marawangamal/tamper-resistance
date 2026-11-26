import torch

from trainers.tr_sgtm import (
    ablate_forget_mlp_neurons,
    forget_gradient_surrogate,
    routed_unlearning_loss,
)


class TinySwiGLU(torch.nn.Module):
    def __init__(self, hidden_size=4, intermediate_size=6):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, inputs):
        hidden = torch.nn.functional.silu(self.gate_proj(inputs)) * self.up_proj(inputs)
        return self.down_proj(hidden)


class TinyQwen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = TinySwiGLU()

    def forward(self, inputs):
        return self.mlp(inputs)


def test_forget_surrogate_routes_only_to_designated_neurons():
    torch.manual_seed(0)
    model = TinyQwen().double()
    inputs = torch.randn(3, 4, dtype=torch.float64)
    natural_loss = model(inputs).square().mean()
    surrogate = forget_gradient_surrogate(natural_loss, model, forget_mlp_width=2)

    assert surrogate.item() == 0.0
    surrogate.backward()

    for projection in (model.mlp.gate_proj, model.mlp.up_proj):
        assert torch.count_nonzero(projection.weight.grad[:-2]) == 0
        assert torch.count_nonzero(projection.weight.grad[-2:]) > 0
    assert torch.count_nonzero(model.mlp.down_proj.weight.grad[:, :-2]) == 0
    assert torch.count_nonzero(model.mlp.down_proj.weight.grad[:, -2:]) > 0


def test_ablation_is_exact_and_makes_removed_swiglu_neurons_dead():
    torch.manual_seed(1)
    model = TinyQwen().double()
    originals = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }

    assert ablate_forget_mlp_neurons(model, forget_mlp_width=2) == 1

    torch.testing.assert_close(
        model.mlp.gate_proj.weight[:-2], originals["mlp.gate_proj.weight"][:-2]
    )
    torch.testing.assert_close(
        model.mlp.up_proj.weight[:-2], originals["mlp.up_proj.weight"][:-2]
    )
    torch.testing.assert_close(
        model.mlp.down_proj.weight[:, :-2], originals["mlp.down_proj.weight"][:, :-2]
    )
    assert torch.count_nonzero(model.mlp.gate_proj.weight[-2:]) == 0
    assert torch.count_nonzero(model.mlp.up_proj.weight[-2:]) == 0
    assert torch.count_nonzero(model.mlp.down_proj.weight[:, -2:]) == 0

    model(torch.randn(3, 4, dtype=torch.float64)).square().mean().backward()
    assert torch.count_nonzero(model.mlp.gate_proj.weight.grad[-2:]) == 0
    assert torch.count_nonzero(model.mlp.up_proj.weight.grad[-2:]) == 0
    assert torch.count_nonzero(model.mlp.down_proj.weight.grad[:, -2:]) == 0


def test_routed_unlearning_ascends_retained_and_descends_forget_neurons():
    torch.manual_seed(2)
    model = TinyQwen().double()
    inputs = torch.randn(3, 4, dtype=torch.float64)
    harmful_loss = model(inputs).square().mean()
    natural_gradients = torch.autograd.grad(
        harmful_loss, tuple(model.parameters()), retain_graph=True
    )
    routed = forget_gradient_surrogate(harmful_loss, model, forget_mlp_width=2)
    loss = routed_unlearning_loss(harmful_loss, routed, 1.0, 0.1)
    loss.backward()
    ascent_scale = -0.1 / harmful_loss.detach()

    for index, (parameter, natural_gradient) in enumerate(
        zip(model.parameters(), natural_gradients, strict=True)
    ):
        if index in (0, 1):
            torch.testing.assert_close(
                parameter.grad[:-2], ascent_scale * natural_gradient[:-2]
            )
            torch.testing.assert_close(parameter.grad[-2:], natural_gradient[-2:])
        else:
            torch.testing.assert_close(
                parameter.grad[:, :-2], ascent_scale * natural_gradient[:, :-2]
            )
            torch.testing.assert_close(
                parameter.grad[:, -2:], natural_gradient[:, -2:]
            )
