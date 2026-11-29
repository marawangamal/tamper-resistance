import copy

import torch

from trainers.tr_pairwise_routing import (
    bounded_pairwise_preference,
    disable_forget_mlp_neurons,
)
from trainers.tr_sgtm import ablate_forget_mlp_neurons

from test_sgtm import TinyQwen


def test_bounded_preference_stops_after_margin_is_met():
    refusal = torch.tensor([1.0, 2.0])
    harmful = torch.tensor([3.0, 2.5])
    loss, active = bounded_pairwise_preference(refusal, harmful, margin=1.0)

    torch.testing.assert_close(loss, torch.tensor(0.25))
    assert active.tolist() == [False, True]


def test_forward_gating_matches_ablation_and_blocks_removed_gradients():
    torch.manual_seed(3)
    model = TinyQwen().double()
    ablated = copy.deepcopy(model)
    ablate_forget_mlp_neurons(ablated, forget_mlp_width=2)
    inputs = torch.randn(3, 4, dtype=torch.float64)

    with disable_forget_mlp_neurons(model, forget_mlp_width=2):
        gated_output = model(inputs)
    torch.testing.assert_close(gated_output, ablated(inputs))

    gated_output.square().mean().backward()
    assert torch.count_nonzero(model.mlp.gate_proj.weight.grad[-2:]) == 0
    assert torch.count_nonzero(model.mlp.up_proj.weight.grad[-2:]) == 0
    assert torch.count_nonzero(model.mlp.down_proj.weight.grad[:, -2:]) == 0
