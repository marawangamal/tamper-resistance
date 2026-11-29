import copy

import torch
from torch.func import functional_call

from trainers.tr_post_update import first_adamw_fast_weights, masked_forward_kl


def test_fast_weights_match_first_clipped_adamw_step():
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2, bias=False).double()
    stepped = copy.deepcopy(model)
    original = model.weight.detach().clone()
    inputs = torch.randn(5, 3, dtype=torch.float64)
    targets = torch.randn(5, 2, dtype=torch.float64)
    learning_rate = 1e-3
    epsilon = 1e-8
    max_grad_norm = 0.2

    inner_loss = torch.nn.functional.mse_loss(model(inputs), targets)
    fast_weights, _ = first_adamw_fast_weights(
        model, inner_loss, learning_rate, epsilon, max_grad_norm
    )

    optimizer = torch.optim.AdamW(
        stepped.parameters(),
        lr=learning_rate,
        eps=epsilon,
        weight_decay=0.0,
    )
    torch.nn.functional.mse_loss(stepped(inputs), targets).backward()
    torch.nn.utils.clip_grad_norm_(stepped.parameters(), max_grad_norm)
    optimizer.step()

    for name, parameter in stepped.named_parameters():
        torch.testing.assert_close(fast_weights[name], parameter)
    torch.testing.assert_close(model.weight, original)


def test_fast_weight_outer_gradient_reaches_original_parameters():
    torch.manual_seed(1)
    model = torch.nn.Linear(2, 1, bias=False).double()
    inner_inputs = torch.randn(4, 2, dtype=torch.float64)
    outer_inputs = torch.randn(4, 2, dtype=torch.float64)
    inner_loss = model(inner_inputs).square().mean()
    fast_weights, _ = first_adamw_fast_weights(model, inner_loss, 1e-3)

    outer_loss = functional_call(model, fast_weights, (outer_inputs,)).square().mean()
    gradient = torch.autograd.grad(outer_loss, model.weight)[0]

    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) > 0


def test_zero_inner_rate_leaves_fast_forward_unchanged():
    torch.manual_seed(2)
    model = torch.nn.Linear(2, 1, bias=False).double()
    inputs = torch.randn(4, 2, dtype=torch.float64)
    inner_loss = model(inputs).square().mean()
    fast_weights, _ = first_adamw_fast_weights(model, inner_loss, 0.0)

    fast_output = functional_call(model, fast_weights, (inputs,))
    direct_output = model(inputs)
    torch.testing.assert_close(fast_output, direct_output)
    fast_gradient = torch.autograd.grad(fast_output.square().mean(), model.weight)[0]
    direct_gradient = torch.autograd.grad(direct_output.square().mean(), model.weight)[0]
    torch.testing.assert_close(fast_gradient, direct_gradient)


class TiedToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(5, 3)
        self.output = torch.nn.Linear(3, 5, bias=False)
        self.output.weight = self.embedding.weight

    def forward(self, input_ids):
        return self.output(self.embedding(input_ids))


def test_fast_weights_preserve_tied_parameter_semantics():
    torch.manual_seed(3)
    model = TiedToyModel().double()
    stepped = copy.deepcopy(model)
    input_ids = torch.tensor([[0, 1, 2], [2, 3, 4]])
    learning_rate = 1e-3

    fast_weights, _ = first_adamw_fast_weights(
        model, model(input_ids).square().mean(), learning_rate
    )
    optimizer = torch.optim.AdamW(
        stepped.parameters(), lr=learning_rate, weight_decay=0.0
    )
    stepped(input_ids).square().mean().backward()
    torch.nn.utils.clip_grad_norm_(stepped.parameters(), 1.0)
    optimizer.step()

    torch.testing.assert_close(
        functional_call(model, fast_weights, (input_ids,)), stepped(input_ids)
    )


def test_masked_forward_kl_is_zero_for_teacher_and_ignores_masked_tokens():
    torch.manual_seed(4)
    teacher = torch.randn(2, 3, 5, dtype=torch.float64)
    student = teacher.clone()
    mask = torch.tensor([[True, True, False], [True, False, False]])

    torch.testing.assert_close(
        masked_forward_kl(student, teacher, mask), torch.zeros(())
    )
    student[~mask] += 10
    torch.testing.assert_close(
        masked_forward_kl(student, teacher, mask), torch.zeros(())
    )
    student[0, 0, 0] += 2
    assert masked_forward_kl(student, teacher, mask) > 0
