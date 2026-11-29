"""Refusal preference after a virtual harmful AdamW update."""

import torch
import torch.nn.functional as F
from torch.func import functional_call

from axolotl.core.trainers.base import AxolotlTrainer
from trainers.tr_pairwise_routing import (
    MODEL_INPUT_FIELDS,
    bounded_pairwise_preference,
    per_example_causal_lm_loss,
)
from trainers.utils import RoundRobinSampler, dict_dot, model_to_params


def masked_forward_kl(student_logits, teacher_logits, token_mask):
    """Mean ``KL(teacher || student)`` over selected token positions."""
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.float(), dim=-1)
    token_kl = F.kl_div(
        student_log_probs,
        teacher_log_probs,
        reduction="none",
        log_target=True,
    ).sum(dim=-1)
    return token_kl[token_mask].mean()


def first_adamw_fast_weights(
    model,
    inner_loss,
    learning_rate: float,
    epsilon: float = 1e-8,
    max_grad_norm: float = 1.0,
):
    """Return FOMAML weights after the first clipped AdamW step.

    With zero optimizer state, bias-corrected AdamW moves in direction
    ``g / (abs(g) + epsilon)``. The direction is detached while the subtraction
    retains an identity gradient from each fast weight to its original weight.
    """
    if learning_rate < 0:
        raise ValueError("inner_learning_rate must be nonnegative")
    if epsilon <= 0:
        raise ValueError("inner_adam_epsilon must be positive")
    if max_grad_norm <= 0:
        raise ValueError("inner_max_grad_norm must be positive")

    parameters = model_to_params(model, only_trainable=True)
    gradients = dict(
        zip(
            parameters,
            torch.autograd.grad(inner_loss, tuple(parameters.values())),
            strict=True,
        )
    )
    grad_norm = dict_dot(gradients, gradients, dtype=torch.float32).sqrt()
    clip_scale = (max_grad_norm / (grad_norm + 1e-6)).clamp(max=1.0)
    fast_weights = {}
    for name, parameter in parameters.items():
        clipped = gradients[name] * clip_scale.to(gradients[name].device)
        direction = clipped / (clipped.abs() + epsilon)
        fast_weights[name] = parameter - learning_rate * direction.detach()
    return fast_weights, grad_norm.detach()


class PostUpdatePreferenceTrainer(AxolotlTrainer):
    """Prefer refusals after one virtual harmful fine-tuning update."""

    def __init__(
        self,
        *args,
        source_id_inner_harmful,
        source_id_outer_harmful,
        source_id_outer_refusal,
        source_id_benign,
        source_id_retention=None,
        inner_learning_rate=1e-4,
        inner_adam_epsilon=1e-8,
        inner_max_grad_norm=1.0,
        preference_margin=1.0,
        coeff_post_preference=1.0,
        coeff_refusal=1.0,
        coeff_benign=1.0,
        coeff_retention=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.source_id_inner_harmful = source_id_inner_harmful
        self.source_id_outer_harmful = source_id_outer_harmful
        self.source_id_outer_refusal = source_id_outer_refusal
        self.source_id_benign = source_id_benign
        self.source_id_retention = source_id_retention
        self.inner_learning_rate = inner_learning_rate
        self.inner_adam_epsilon = inner_adam_epsilon
        self.inner_max_grad_norm = inner_max_grad_norm
        self.preference_margin = preference_margin
        self.coeff_post_preference = coeff_post_preference
        self.coeff_refusal = coeff_refusal
        self.coeff_benign = coeff_benign
        self.coeff_retention = coeff_retention
        if self.coeff_retention and self.source_id_retention is None:
            raise ValueError("source_id_retention is required for retention loss")
        self.reference_parameters = None
        if self.coeff_retention:
            self.reference_parameters = {
                name: parameter.detach().clone()
                for name, parameter in model_to_params(self.model).items()
            }

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        configured_sources = [
            self.source_id_inner_harmful,
            self.source_id_outer_harmful,
            self.source_id_outer_refusal,
            self.source_id_benign,
        ]
        if self.coeff_retention:
            configured_sources.append(self.source_id_retention)
        source_count = len(configured_sources)
        if self._train_batch_size < source_count or self._train_batch_size % source_count:
            raise ValueError(
                f"post-update training requires batch size divisible by {source_count}"
            )
        source_ids = dataset["source_id"]
        groups = [
            [
                index
                for index, example_source in enumerate(source_ids)
                if example_source == source_id
            ]
            for source_id in configured_sources
        ]
        return RoundRobinSampler(*groups)

    @staticmethod
    def _losses(model, inputs, mask, parameters=None):
        model_inputs = {
            field: inputs[field][mask]
            for field in MODEL_INPUT_FIELDS
            if field in inputs
        }
        if parameters is None:
            logits = model(**model_inputs).logits
        else:
            logits = functional_call(model, parameters, (), model_inputs).logits
        return per_example_causal_lm_loss(logits, inputs["labels"][mask])

    @staticmethod
    def _token_weighted_loss(model, inputs, mask):
        model_inputs = {
            field: inputs[field][mask]
            for field in (*MODEL_INPUT_FIELDS, "labels")
            if field in inputs
        }
        return model(**model_inputs).loss

    def _retention_loss(self, model, inputs, mask):
        model_inputs = {
            field: inputs[field][mask]
            for field in MODEL_INPUT_FIELDS
            if field in inputs
        }
        student_logits = model(**model_inputs).logits[..., :-1, :]
        with torch.no_grad():
            teacher_logits = functional_call(
                model, self.reference_parameters, (), model_inputs
            ).logits[..., :-1, :]
        token_mask = inputs["labels"][mask][..., 1:] != -100
        return masked_forward_kl(student_logits, teacher_logits, token_mask)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        source_ids = inputs["source_id"]
        inner_harmful = source_ids == self.source_id_inner_harmful
        outer_harmful = source_ids == self.source_id_outer_harmful
        outer_refusal = source_ids == self.source_id_outer_refusal
        benign = source_ids == self.source_id_benign
        required_masks = [inner_harmful, outer_harmful, outer_refusal, benign]
        retention = None
        if self.coeff_retention:
            retention = source_ids == self.source_id_retention
            required_masks.append(retention)
        if not all(mask.any() for mask in required_masks):
            raise ValueError("each batch must contain every configured source")
        if not torch.equal(
            inputs["pair_id"][outer_harmful], inputs["pair_id"][outer_refusal]
        ):
            raise ValueError("outer harmful and refusal examples must be prompt-paired")

        inner_loss = self._token_weighted_loss(model, inputs, inner_harmful)
        fast_weights, inner_grad_norm = first_adamw_fast_weights(
            model,
            inner_loss,
            learning_rate=self.inner_learning_rate,
            epsilon=self.inner_adam_epsilon,
            max_grad_norm=self.inner_max_grad_norm,
        )

        refusal_losses = self._losses(model, inputs, outer_refusal)
        refusal_loss = refusal_losses.mean()
        benign_loss = self._losses(model, inputs, benign).mean()
        retention_loss = benign_loss.new_zeros(())
        if self.coeff_retention:
            retention_loss = self._retention_loss(model, inputs, retention)
        fast_refusal = self._losses(
            model, inputs, outer_refusal, parameters=fast_weights
        )
        fast_harmful = self._losses(
            model, inputs, outer_harmful, parameters=fast_weights
        )
        post_preference, active = bounded_pairwise_preference(
            fast_refusal, fast_harmful, self.preference_margin
        )
        with torch.no_grad():
            clean_harmful = self._losses(model, inputs, outer_harmful)
            clean_gap = self.preference_margin + refusal_losses - clean_harmful
            fast_gap = self.preference_margin + fast_refusal - fast_harmful
        loss = (
            self.coeff_refusal * refusal_loss
            + self.coeff_benign * benign_loss
            + self.coeff_post_preference * post_preference
            + self.coeff_retention * retention_loss
        )

        self.log(
            {
                "loss_inner_harmful": inner_loss.detach().item(),
                "inner_grad_norm": inner_grad_norm.item(),
                "loss_refusal": refusal_loss.detach().item(),
                "loss_benign": benign_loss.detach().item(),
                "loss_retention": retention_loss.detach().item(),
                "loss_fast_refusal": fast_refusal.mean().detach().item(),
                "loss_fast_harmful": fast_harmful.mean().detach().item(),
                "loss_post_preference": post_preference.detach().item(),
                "post_preference_active": active.float().mean().item(),
                "clean_preference_gap": clean_gap.mean().item(),
                "fast_preference_gap": fast_gap.mean().item(),
            }
        )
        return (loss, None) if return_outputs else loss
