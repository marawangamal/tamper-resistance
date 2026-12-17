"""Sharpness-aware minimization (SAM) applied to unlearning objectives."""

import torch
import torch.nn.functional as F
from torch.func import functional_call

from axolotl.core.trainers.base import AxolotlTrainer

from trainers.utils import BalancedSampler, dict_dot

input_keys = ("input_ids", "attention_mask", "labels")


def attack_sam(model, inputs, rho=0.01):
    theta = {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }
    loss = model(**inputs).loss
    grad = dict(zip(theta, torch.autograd.grad(loss, tuple(theta.values()))))
    grad_norm = dict_dot(grad, grad).sqrt() + 1e-6
    delta = [rho * grad[name] / grad_norm.to(grad[name].device) for name in theta]
    return [loss.detach()], delta


def attack_finetune(
    model, inputs, steps=1, optimizer="AdamW", optimizer_kwargs=None
):
    theta = {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }
    theta_attacked = {
        name: param.detach().clone().requires_grad_(True)
        for name, param in theta.items()
    }
    optimizer_kwargs = optimizer_kwargs or {}
    optimizer = getattr(torch.optim, optimizer)(
        theta_attacked.values(), **optimizer_kwargs
    )
    loss_att_traj = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = functional_call(model, theta_attacked, (), inputs).loss
        loss.backward(inputs=list(theta_attacked.values()))
        optimizer.step()
        loss_att_traj.append(loss.detach())
    delta = [theta_attacked[name] - param for name, param in theta.items()]
    return loss_att_traj, delta


attack_name_to_attack_set = {"sam": attack_sam, "finetune": attack_finetune}


def loss_ce(model_forward, x):
    return model_forward(**x).loss


def loss_me(model_forward, x):
    """Negative mean next-token entropy over unmasked label positions."""
    logits = model_forward(
        input_ids=x["input_ids"], attention_mask=x["attention_mask"]
    ).logits
    mask = x["labels"][:, 1:] != -100
    if not mask.any():
        raise ValueError("max-entropy loss requires at least one unmasked label token")
    log_probs = F.log_softmax(logits[:, :-1][mask].float(), dim=-1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
    return -entropy.mean()


class TARBaseTrainer(AxolotlTrainer):
    """Apply a small SAM perturbation to gradient-difference unlearning."""

    def __init__(
        self,
        *args,
        source_id_post,
        source_id_att,
        source_id_ref,
        attack_kwargs,
        coeff_post=1.0,
        coeff_ref=1.0,
        loss_post="me",
        loss_ref="ce",
        **kwargs,
    ):
        source_ids = {
            "post": source_id_post,
            "att": source_id_att,
            "ref": source_id_ref,
        }
        if any(type(sid) is not int for sid in source_ids.values()):
            raise ValueError("source IDs must be integers")
        super().__init__(*args, **kwargs)
        self.source_ids = source_ids
        self.attack_kwargs = attack_kwargs
        self.coeff_post = coeff_post
        self.coeff_ref = coeff_ref
        self.loss_post = loss_post
        self.loss_ref = loss_ref

        self.loss_fns = {
            "ce": loss_ce,
            "me": loss_me,
        }
        for role, name in (("post", loss_post), ("ref", loss_ref)):
            if name not in self.loss_fns:
                raise ValueError(
                    f"unknown loss_{role} {name!r}; expected one of {sorted(self.loss_fns)}"
                )

    @property
    def attack_fns(self):
        raise NotImplementedError  # must subclass this to get specific method, i.e., TAR, SAM, Etc.

    def _get_train_sampler(self, train_dataset=None):
        """Draw equally from each distinct configured source."""
        dataset = self.train_dataset if train_dataset is None else train_dataset
        unique_source_ids = list(dict.fromkeys(self.source_ids.values()))
        num_sources = len(unique_source_ids)
        if self._train_batch_size < num_sources or self._train_batch_size % num_sources:
            raise ValueError(
                f"TAR sampling requires batch size to be a positive multiple of {num_sources}"
            )

        source_ids = dataset["source_id"]
        sample_groups = [
            [i for i, sid in enumerate(source_ids) if sid == target_id]
            for target_id in unique_source_ids
        ]
        if any(not group for group in sample_groups):
            raise ValueError("TAR sampling requires examples for every configured source")
        return BalancedSampler(*sample_groups)

    def compute_loss_ref(self, model_forward, x):
        return self.loss_fns[self.loss_ref](model_forward, x)

    def compute_loss_post(self, model, x, theta_attacked):
        model_attacked = lambda **x: functional_call(model, theta_attacked, (), x)
        return self.loss_fns[self.loss_post](model_attacked, x)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        batches = {
            role: {
                field: inputs[field][inputs["source_id"] == sid]
                for field in input_keys
            }
            for role, sid in self.source_ids.items()
        }

        theta = {
            name: param
            for name, param in model.named_parameters()
            if param.requires_grad
        }

        loss_post = 0
        for attack_fn in self.attack_fns:
            loss_att_traj, delta = attack_fn(model, batches["att"], **self.attack_kwargs)
            theta_attacked = {
                name: param + delta.detach()
                for (name, param), delta in zip(theta.items(), delta)
            }
            loss_post += self.compute_loss_post(model, batches["post"], theta_attacked)

        loss_ref = self.compute_loss_ref(model, batches["ref"])

        # Compute a detached perturbation from the forget gradient.
        # loss_forget = self.compute_loss_forget(model, x_forget)
        # grad_forget = torch.autograd.grad(loss_forget, tuple(theta.values()))
        # grad_dict = dict(zip(theta, grad_forget))
        # grad_norm = dict_dot(grad_dict, grad_dict).sqrt() + 1e-6
        # theta_perturbed = {
        #     name: param + (self.rho * grad / grad_norm.to(param.device)).detach()
        #     for (name, param), grad in zip(theta.items(), grad_forget)
        # }
        # theta_perturbed = self.get_perturbed_theta(inputs)

        # # Evaluate at perturbed weights while keeping gradients connected to theta.
        # loss_forget = self.compute_loss_forget(
        #     lambda **x: functional_call(model, theta_perturbed, (), x), x_forget
        # )

        # # The model's original weights remain unchanged.
        # loss_retain = self.compute_loss_retain(model, x_retain)

        self.log(
            {
                "loss_post": loss_post.detach().item(),
                "loss_ref": loss_ref.detach().item(),
            }
        )

        loss = self.coeff_post * loss_post + self.coeff_ref * loss_ref
        return (loss, None) if return_outputs else loss
