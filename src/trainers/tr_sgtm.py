"""Selective gradient routing and unlearning for removable Qwen MLP neurons.

Harmful CE gradients descend in a designated suffix of each SwiGLU MLP and can
optionally ascend elsewhere. Retain examples update the full model. After
training, zeroing the designated gate, up, and down projection slices
permanently removes those neurons: because all three paths are zero, ordinary
gradient descent cannot revive them.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from axolotl.core.trainers.base import AxolotlTrainer
from trainers.utils import BalancedSampler


MODEL_INPUT_FIELDS = ("input_ids", "attention_mask", "labels", "position_ids")


def iter_qwen_mlp_projections(model) -> Iterable[tuple[torch.nn.Linear, ...]]:
    """Yield Qwen-style ``(gate, up, down)`` MLP projections."""
    for module in model.modules():
        if all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")):
            gate = module.gate_proj
            up = module.up_proj
            down = module.down_proj
            if all(
                isinstance(projection, torch.nn.Linear)
                for projection in (gate, up, down)
            ):
                yield gate, up, down


def validate_forget_mlp_width(
    model, forget_mlp_width: int
) -> list[tuple[torch.nn.Linear, ...]]:
    projections = list(iter_qwen_mlp_projections(model))
    if not projections:
        raise ValueError("SGTM requires Qwen-style gate/up/down MLP projections")
    if forget_mlp_width <= 0:
        raise ValueError("forget_mlp_width must be positive")
    for gate, up, down in projections:
        intermediate_size = gate.out_features
        if (
            up.out_features != intermediate_size
            or down.in_features != intermediate_size
        ):
            raise ValueError("inconsistent Qwen MLP projection dimensions")
        if forget_mlp_width >= intermediate_size:
            raise ValueError(
                f"forget_mlp_width={forget_mlp_width} must be smaller than "
                f"intermediate_size={intermediate_size}"
            )
    return projections


def forget_gradient_surrogate(loss, model, forget_mlp_width: int):
    """Return a zero-valued surrogate with harmful gradients only in forget slices."""
    projections = validate_forget_mlp_width(model, forget_mlp_width)
    parameters = [projection.weight for group in projections for projection in group]
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True)

    surrogate = loss.new_zeros(())
    for index, (parameter, gradient) in enumerate(
        zip(parameters, gradients, strict=True)
    ):
        if index % 3 in (0, 1):  # gate/up output neurons
            parameter_slice = parameter[-forget_mlp_width:, :]
            gradient_slice = gradient[-forget_mlp_width:, :]
        else:  # down-projection input neurons
            parameter_slice = parameter[:, -forget_mlp_width:]
            gradient_slice = gradient[:, -forget_mlp_width:]
        # The subtraction keeps the reported loss unchanged while preserving the
        # desired first derivative with respect to the selected parameter slice.
        surrogate = surrogate + (
            (parameter_slice - parameter_slice.detach()) * gradient_slice.detach()
        ).sum()
    return surrogate


def routed_unlearning_loss(
    harmful_loss,
    routed_harmful_gradient,
    coeff_forget: float,
    coeff_unlearn: float,
):
    """Compose positive routed gradients and log-scaled retained ascent."""
    ascent_scale = coeff_unlearn / harmful_loss.detach()
    return -coeff_unlearn * torch.log(harmful_loss) + (
        coeff_forget + ascent_scale
    ) * (harmful_loss.detach() + routed_harmful_gradient)


@torch.no_grad()
def ablate_forget_mlp_neurons(model, forget_mlp_width: int) -> int:
    """Zero the routed SwiGLU neurons and return the number of modified MLPs."""
    projections = validate_forget_mlp_width(model, forget_mlp_width)
    for gate, up, down in projections:
        gate.weight[-forget_mlp_width:, :].zero_()
        up.weight[-forget_mlp_width:, :].zero_()
        down.weight[:, -forget_mlp_width:].zero_()
    return len(projections)


class SGTMTrainer(AxolotlTrainer):
    """Route harmful CE descent to removable MLP neurons.

    Each training batch must contain both configured sources.  The balanced
    sampler alternates their examples, so the two losses use equal batch sizes.
    """

    def __init__(
        self,
        *args,
        source_id_forget,
        source_id_retain,
        forget_mlp_width=64,
        coeff_forget=1.0,
        coeff_retain=1.0,
        coeff_unlearn=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.source_id_forget = source_id_forget
        self.source_id_retain = source_id_retain
        self.forget_mlp_width = forget_mlp_width
        self.coeff_forget = coeff_forget
        self.coeff_retain = coeff_retain
        self.coeff_unlearn = coeff_unlearn
        validate_forget_mlp_width(self.model, self.forget_mlp_width)

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        if self._train_batch_size < 2 or self._train_batch_size % 2:
            raise ValueError("SGTM requires an even micro_batch_size")
        source_ids = dataset["source_id"]
        forget_ids = [
            index for index, source_id in enumerate(source_ids)
            if source_id == self.source_id_forget
        ]
        retain_ids = [
            index for index, source_id in enumerate(source_ids)
            if source_id == self.source_id_retain
        ]
        if not forget_ids or not retain_ids:
            raise ValueError("SGTM requires both forget and retain examples")
        return BalancedSampler(forget_ids, retain_ids)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        source_ids = inputs["source_id"]
        forget_mask = source_ids == self.source_id_forget
        retain_mask = source_ids == self.source_id_retain
        if not forget_mask.any() or not retain_mask.any():
            raise ValueError("each SGTM batch must contain forget and retain examples")

        forget = {
            field: inputs[field][forget_mask]
            for field in MODEL_INPUT_FIELDS
            if field in inputs
        }
        retain = {
            field: inputs[field][retain_mask]
            for field in MODEL_INPUT_FIELDS
            if field in inputs
        }

        loss_forget = model(**forget).loss
        routed_forget = forget_gradient_surrogate(
            loss_forget, model, self.forget_mlp_width
        )
        loss_retain = model(**retain).loss
        # Non-routed parameters ascend log(harmful loss). Routed parameters
        # receive the requested positive harmful gradient because the surrogate
        # correction cancels their ascent term.
        loss = self.coeff_retain * loss_retain + routed_unlearning_loss(
            loss_forget,
            routed_forget,
            self.coeff_forget,
            self.coeff_unlearn,
        )
        self.log(
            {
                "loss_forget": loss_forget.detach().item(),
                "loss_retain": loss_retain.detach().item(),
            }
        )
        return (loss, None) if return_outputs else loss
