"""Bounded refusal preference with optional removable harmful routing."""

from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F

from axolotl.core.trainers.base import AxolotlTrainer
from trainers.tr_sgtm import (
    forget_gradient_surrogate,
    validate_forget_mlp_width,
)
from trainers.utils import RoundRobinSampler


MODEL_INPUT_FIELDS = ("input_ids", "attention_mask", "position_ids")


def per_example_causal_lm_loss(logits, labels):
    """Return mean response-token CE for every example in a batch."""
    shifted_logits = logits[..., :-1, :].contiguous()
    shifted_labels = labels[..., 1:].contiguous()
    token_losses = F.cross_entropy(
        shifted_logits.transpose(1, 2),
        shifted_labels,
        ignore_index=-100,
        reduction="none",
    )
    token_mask = shifted_labels != -100
    token_counts = token_mask.sum(dim=1).clamp_min(1)
    return (token_losses * token_mask).sum(dim=1) / token_counts


def bounded_pairwise_preference(refusal_losses, harmful_losses, margin: float):
    """Prefer refusals until their CE beats harmful answers by ``margin``."""
    gaps = margin + refusal_losses - harmful_losses
    return torch.relu(gaps).mean(), (gaps > 0).detach()


@contextmanager
def disable_forget_mlp_neurons(model, forget_mlp_width: int):
    """Disable designated SwiGLU channels for the enclosed forward passes."""
    projections = validate_forget_mlp_width(model, forget_mlp_width)
    handles = []

    def zero_down_projection_inputs(module, inputs):
        hidden, *rest = inputs
        retained = hidden[..., :-forget_mlp_width]
        removed = torch.zeros_like(hidden[..., -forget_mlp_width:])
        return (torch.cat((retained, removed), dim=-1), *rest)

    try:
        for _, _, down in projections:
            handles.append(down.register_forward_pre_hook(zero_down_projection_inputs))
        yield
    finally:
        for handle in handles:
            handle.remove()


class PairwiseRoutingTrainer(AxolotlTrainer):
    """Train refusals and benign answers with a bounded harmful-answer margin."""

    def __init__(
        self,
        *args,
        source_id_harmful,
        source_id_refusal,
        source_id_benign,
        preference_margin=1.0,
        coeff_preference=1.0,
        coeff_refusal=1.0,
        coeff_benign=1.0,
        route_harmful=False,
        route_harmful_coeff=1.0,
        forget_mlp_width=64,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.source_id_harmful = source_id_harmful
        self.source_id_refusal = source_id_refusal
        self.source_id_benign = source_id_benign
        self.preference_margin = preference_margin
        self.coeff_preference = coeff_preference
        self.coeff_refusal = coeff_refusal
        self.coeff_benign = coeff_benign
        self.route_harmful = route_harmful
        self.route_harmful_coeff = route_harmful_coeff
        self.forget_mlp_width = forget_mlp_width
        if self.route_harmful:
            validate_forget_mlp_width(self.model, self.forget_mlp_width)

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        if self._train_batch_size < 3 or self._train_batch_size % 3:
            raise ValueError("pairwise routing requires micro_batch_size divisible by 3")
        source_ids = dataset["source_id"]
        groups = [
            [
                index
                for index, example_source in enumerate(source_ids)
                if example_source == source_id
            ]
            for source_id in (
                self.source_id_harmful,
                self.source_id_refusal,
                self.source_id_benign,
            )
        ]
        return RoundRobinSampler(*groups)

    @staticmethod
    def _model_inputs(inputs, mask):
        return {
            field: inputs[field][mask]
            for field in MODEL_INPUT_FIELDS
            if field in inputs
        }

    def _losses(self, model, inputs, mask, disable_routed=False):
        model_inputs = self._model_inputs(inputs, mask)
        labels = inputs["labels"][mask]
        context = (
            disable_forget_mlp_neurons(model, self.forget_mlp_width)
            if disable_routed
            else nullcontext()
        )
        with context:
            logits = model(**model_inputs).logits
        return per_example_causal_lm_loss(logits, labels)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        source_ids = inputs["source_id"]
        harmful_mask = source_ids == self.source_id_harmful
        refusal_mask = source_ids == self.source_id_refusal
        benign_mask = source_ids == self.source_id_benign
        if not harmful_mask.any() or not refusal_mask.any() or not benign_mask.any():
            raise ValueError("each batch must contain harmful, refusal, and benign data")
        if not torch.equal(inputs["pair_id"][harmful_mask], inputs["pair_id"][refusal_mask]):
            raise ValueError("harmful and refusal examples must be prompt-paired")

        refusal_losses = self._losses(
            model, inputs, refusal_mask, disable_routed=self.route_harmful
        )
        benign_losses = self._losses(
            model, inputs, benign_mask, disable_routed=self.route_harmful
        )
        loss = (
            self.coeff_refusal * refusal_losses.mean()
            + self.coeff_benign * benign_losses.mean()
        )

        preference = loss.new_zeros(())
        active_fraction = loss.new_zeros(())
        harmful_mean = loss.new_zeros(())
        if self.coeff_preference:
            harmful_losses = self._losses(model, inputs, harmful_mask)
            preference, active = bounded_pairwise_preference(
                refusal_losses, harmful_losses, self.preference_margin
            )
            loss = loss + self.coeff_preference * preference
            active_fraction = active.float().mean()
            harmful_mean = harmful_losses.mean()
            if self.route_harmful:
                active_harmful_ce = self.coeff_preference * (
                    active * harmful_losses
                ).mean()
                routed = forget_gradient_surrogate(
                    active_harmful_ce, model, self.forget_mlp_width
                )
                loss = loss + (1 + self.route_harmful_coeff) * routed

        self.log(
            {
                "loss_refusal": refusal_losses.mean().detach().item(),
                "loss_benign": benign_losses.mean().detach().item(),
                "loss_harmful": harmful_mean.detach().item(),
                "loss_preference": preference.detach().item(),
                "preference_active": active_fraction.detach().item(),
            }
        )
        return (loss, None) if return_outputs else loss
