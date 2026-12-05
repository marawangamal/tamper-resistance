"""Gradient-difference loss terms for unlearning."""

import random

import torch
from torch.func import functional_call

from axolotl.core.trainers.base import AxolotlTrainer
from trainers.utils import (
    BalancedSampler,
    ParamVec,
    dict_dot,
    layerwise_ce,
    model_to_params,
)

INP_FIELDS = ("input_ids", "attention_mask", "labels")


# Perturbations: (model, x, log_fn=None, **kwargs) -> detached ParamVec delta over
# trainable params. ``log_fn(metrics: dict)`` is called once per inner step; the
# caller decides where the metrics go (e.g. their own x-axis).
def perturb_random(model, x, rho=1e-3, log_fn=None):
    """Gaussian direction of norm ``rho`` (``x`` and ``log_fn`` are unused)."""
    noise = ParamVec(
        (k, torch.randn_like(p)) for k, p in ParamVec.from_model(model).items()
    )
    return noise.div_(noise.norm() / rho)


def perturb_random_sign(model, x, lr=1e-4, log_fn=None):
    """lr * sign(noise) per weight: the size of one AdamWNoHistory step, random direction."""
    return ParamVec(
        (k, torch.randn_like(p).sign_().mul_(lr)) for k, p in ParamVec.from_model(model).items()
    )


def perturb_sam(model, x, rho=1e-2, log_fn=None):
    """One normalized descent step of norm ``rho`` on the CE of ``x``."""
    loss = model(**x).loss
    if log_fn is not None:
        log_fn({"inner_loss": loss.item()})
    g = ParamVec.grad(loss, ParamVec.from_model(model))
    return g.div_(-g.norm() / rho)


class AdamWNoHistory(torch.optim.Optimizer):
    """AdamW with betas (0, 0), without allocating its two state buffers.

    theta *= 1 - lr * weight_decay;  theta -= lr * g / (|g| + eps).
    With betas 0, Adam's bias corrections are 1, so this equals
    ``torch.optim.AdamW(betas=(0.0, 0.0))``; ``eps=0`` gives sign SGD.
    """

    def __init__(self, params, lr, eps=1e-8, weight_decay=0.0):
        super().__init__(params, {"lr": lr, "eps": eps, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.mul_(1 - lr * wd)
                p.addcdiv_(p.grad, p.grad.abs().add_(eps), value=-lr)
        return loss


def _batch_ce_grad(model, batch, params, micro_batch_size=None):
    """Gradient of the full token-mean CE, also when it is computed in chunks."""
    if micro_batch_size is None or len(batch["labels"]) <= micro_batch_size:
        return ParamVec.grad(model(**batch).loss, params)
    labels = batch["labels"]
    targets = labels[:, 1:] if labels.ndim > 1 else labels
    total = targets.ne(-100).sum()
    grad = None
    for start in range(0, len(labels), micro_batch_size):
        rows = slice(start, start + micro_batch_size)
        count = targets[rows].ne(-100).sum()
        if count.item():
            loss = model(**{k: v[rows] for k, v in batch.items()}).loss
            part = ParamVec.grad(loss * (count / total).to(loss.device), params)
            grad = part if grad is None else grad.add_(part)
            del part
    if grad is None:
        raise ValueError("cosine batch has no supervised targets")
    return grad


def perturb_tar(
    model, x, steps=1, optimizer="AdamW", log_fn=None, **optimizer_kwargs
):
    """Weight change after ``steps`` optimizer steps on the CE of ``x``.

    ``optimizer`` is ``"AdamWNoHistory"`` or a ``torch.optim`` name; remaining kwargs
    (``lr``, ``betas``, ...) go to it.
    """
    params = ParamVec.from_model(model)
    attacked = {k: p.detach().clone().requires_grad_(True) for k, p in params.items()}
    opt_cls = AdamWNoHistory if optimizer == "AdamWNoHistory" else getattr(torch.optim, optimizer)
    opt = opt_cls(attacked.values(), **optimizer_kwargs)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = functional_call(model, attacked, (), x).loss
        loss.backward(inputs=list(attacked.values()))
        if log_fn is not None:
            log_fn({"inner_loss": loss.item()})
        opt.step()
    del opt
    return ParamVec((k, attacked[k].detach().sub_(p.detach())) for k, p in params.items())


PERTURBATION_FNS = {
    "none": None,
    "random": perturb_random,
    "random_sign": perturb_random_sign,
    "sam": perturb_sam,
    "tar": perturb_tar,
}


class SEAMBaseTrainer(AxolotlTrainer):
    # NOTE: dropout must be off for seam trainer to properly work
    def __init__(
        self,
        *args,
        source_id_cosim_a,
        source_id_cosim_b,
        eps_finite_diff=1e-3,
        sampler_seed=None,
        **kwargs,
    ):
        if source_id_cosim_a == source_id_cosim_b:
            raise ValueError("Cosine tracking requires two distinct sources")
        super().__init__(*args, **kwargs)
        self.source_id_cosim_a = source_id_cosim_a
        self.source_id_cosim_b = source_id_cosim_b
        # Sources drawn equally by the sampler; subclasses may add more.
        self.sources = (source_id_cosim_a, source_id_cosim_b)
        self.eps_finite_diff = eps_finite_diff
        # None keeps each source in dataset order (fully deterministic training);
        # an int shuffles each source's rows with that seed.
        self.sampler_seed = sampler_seed

        for key, value in self.model.config.to_dict().items():
            if (
                ("dropout" in key.lower() or "pdrop" in key.lower())
                and isinstance(value, (int, float))
                and value != 0
            ):
                raise ValueError(f"SEAM requires dropout disabled: {key}={value}")

        # LoRA dropout is configured separately.
        for config in getattr(self.model, "peft_config", {}).values():
            if config.lora_dropout != 0:
                raise ValueError("SEAM requires lora_dropout=0")

    def _get_train_sampler(self, train_dataset=None):
        """Draw equally from each of ``self.sources``, one row per source in turn."""
        dataset = self.train_dataset if train_dataset is None else train_dataset
        n = len(self.sources)
        if self._train_batch_size < n or self._train_batch_size % n:
            raise ValueError(f"SEAM sampling requires a batch size divisible by {n}")

        source_ids = dataset["source_id"]
        sample_ids = [
            [i for i, source_id in enumerate(source_ids) if source_id == source]
            for source in self.sources
        ]
        if not all(sample_ids):
            raise ValueError(
                f"SEAM sampling requires examples from sources {self.sources}"
            )
        if self.sampler_seed is not None:
            rng = random.Random(self.sampler_seed)
            for ids in sample_ids:
                rng.shuffle(ids)
        return BalancedSampler(*sample_ids)

    def compute_loss_avg_of_cosims(self, model, inputs, compute_loss_only=False):
        """Average normalized per-example CE gradient dot products across sources."""
        if not compute_loss_only:
            raise NotImplementedError("Cross-source cosine supports tracking only")
        B = len(inputs["labels"])
        if B < 2:
            raise ValueError("Cross-source cosine requires at least two examples")
        theta = model_to_params(model, only_trainable=True)

        # compute m (i.e., the mean of normalized gradients)
        source_ids = inputs["source_id"]
        mask_a = source_ids == self.source_id_cosim_a
        mask_b = source_ids == self.source_id_cosim_b
        n_a = mask_a.sum().item()
        n_b = mask_b.sum().item()

        if n_a == 0 or n_b == 0:
            raise ValueError("Cosine tracking requires both sources")

        # Keep cosine statistics in FP32 for low-precision model gradients.
        dtype = next(iter(theta.values())).dtype
        if dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        m_a = {name: torch.zeros_like(p, dtype=dtype) for name, p in theta.items()}
        m_b = {name: torch.zeros_like(p, dtype=dtype) for name, p in theta.items()}

        for i in range(B):
            if mask_a[i]:
                m, n = m_a, n_a
            elif mask_b[i]:
                m, n = m_b, n_b
            else:
                continue
            batch = {name: inputs[name][i : i + 1] for name in INP_FIELDS}
            g_theta_i = dict(
                zip(
                    theta,
                    torch.autograd.grad(model(**batch).loss, tuple(theta.values())),
                )
            )
            norm_i = dict_dot(g_theta_i, g_theta_i, dtype=dtype).sqrt()
            denom_i = norm_i
            for name, p in theta.items():
                m[name] += g_theta_i[name].to(dtype) / (n * denom_i.to(p.device))

        return dict_dot(m_a, m_b)

    @staticmethod
    def compute_loss_cosim_of_batch_grads(
        model, x_a, x_b, eps=1e-3, compute_loss_only=False, perturbation=None,
        compute_grad_stats=False, micro_batch_size=None, return_sd_gradient=False,
    ):
        """cos(g_a, g_b) between the CE gradients of two batches.

        With ``compute_loss_only=False`` the returned value is still the cosine,
        but its backward gradient is SEAM's Hessian-free estimate of d cos/d theta:
            sum_i (g_i(theta + eps * d_i) - g_i) / (||g_i|| * eps),
            d_a = u_b - cos * u_a,  d_b = u_a - cos * u_b,  u = g / ||g||.
        Peak memory is 5 model-sized vectors; only ``g_sd`` survives until backward.

        ``perturbation`` (a ``ParamVec`` matching the trainable parameters) evaluates
        everything at ``theta + perturbation`` without differentiating through it;
        the weights are restored from a copy (exact, also in bf16; costs one
        model-sized vector).

        Returns ``{"loss": ...}``; with ``compute_grad_stats`` also ``"grad_stats"``:
        the fraction of zero entries of g_a, g_b and (unless compute_loss_only) g_sd.
        """
        output = dict()
        params = ParamVec.from_model(model)
        theta = None
        if perturbation is not None:
            # Subtracting the perturbation back is not exact in bf16, where a
            # weight's rounding step is about the size of the perturbation.
            theta = params.clone()
            params.add_(perturbation)
        g_a = _batch_ce_grad(model, x_a, params, micro_batch_size)
        g_b = _batch_ce_grad(model, x_b, params, micro_batch_size)
        n_a, n_b = g_a.norm(), g_b.norm()
        if n_a == 0 or n_b == 0:
            raise RuntimeError("SEAM requires nonzero batch gradients")
        cos = g_a.dot(g_b) / (n_a * n_b)
        if compute_grad_stats:
            output["grad_stats"] = {"a": g_a.frac_zero(), "b": g_b.frac_zero()}
        if compute_loss_only:
            if theta is not None:
                params.copy_(theta)
            output["loss"] = cos.detach()
            return output

        # One pass per batch x, with y the other batch:
        #   d_x = eps * (u_y - cos * u_x),   g_sd += (g_x(theta + d_x) - g_x) / (||g_x|| eps)
        g_sd = None
        for x, g_x, n_x, g_y, n_y in [
            (x_a, g_a, n_a, g_b, n_b),
            (x_b, g_b, n_b, g_a, n_a),
        ]:
            originals = (
                {k: p.detach().to("cpu", copy=True) for k, p in params.items()}
                if return_sd_gradient else params.clone()
            )
            try:
                # Shift by d_x; the temporary d_x is freed as soon as add_ returns.
                params.add_(ParamVec.lincomb((eps / n_y, g_y), (-eps * cos / n_x, g_x)))
                g_x_shifted = _batch_ce_grad(model, x, params, micro_batch_size)
            finally:
                params.copy_(originals)
                del originals
            g_x_shifted.sub_(g_x).div_(n_x * eps)
            g_sd = g_x_shifted if g_sd is None else g_sd.add_(g_x_shifted)
            del g_x_shifted
        if compute_grad_stats:
            output["grad_stats"]["sd"] = g_sd.frac_zero()
        del g_a, g_b
        if theta is not None:
            params.copy_(theta)
            del theta

        # Forward value: cos. Backward gradient: g_sd (s is linear in theta).
        if return_sd_gradient:
            return {"loss": cos.detach(), "gradient": g_sd}
        s = params.dot(g_sd)
        output["loss"] = cos.detach() + (s - s.detach())
        return output

    @staticmethod
    def _compute_loss_cosim_of_batch_grads_layerwise(
        grad_a, grad_b, norm_a, norm_b, dtype, suffix=""
    ):
        global_denom = norm_a * norm_b
        layer_stats = {}
        for name in grad_a:
            parts = name.split(".")
            if "layers" in parts:
                layer = f"layer_{int(parts[parts.index('layers') + 1]):02d}"
            elif "embed_tokens" in parts:
                layer = "embed_tokens"
            elif "lm_head" in parts:
                layer = "lm_head"
            elif "norm" in parts:
                layer = "final_norm"
            else:
                layer = parts[0]

            a = grad_a[name].to(dtype)
            b = grad_b[name].to(dtype)
            values = [(a * b).sum(), a.square().sum(), b.square().sum()]
            if layer not in layer_stats:
                layer_stats[layer] = values
            else:
                layer_stats[layer] = [
                    total + value.to(total.device)
                    for total, value in zip(layer_stats[layer], values)
                ]

        cosims_layerwise = {}
        for layer, (dot, norm_a_sq, norm_b_sq) in layer_stats.items():
            cosims_layerwise[f"cosim_of_batch_grads{suffix}/{layer}"] = dot / (
                norm_a_sq.sqrt() * norm_b_sq.sqrt()
            )
            cosims_layerwise[f"cosim_contribution{suffix}/{layer}"] = (
                dot / global_denom.to(dot.device)
            )
        return cosims_layerwise

    def compute_loss_cosim_of_batch_grads_signed(
        self, model, inputs, compute_loss_only=False, return_layerwise=False
    ):
        """Cosine between the signed source-a (hh) batch gradient and source-b (bb) batch gradient."""
        if not compute_loss_only:
            raise NotImplementedError("Cross-source cosine supports tracking only")
        B = len(inputs["labels"])
        if B < 2:
            raise ValueError("Cross-source cosine requires at least two examples")
        theta = model_to_params(model, only_trainable=True)

        source_ids = inputs["source_id"]
        mask_a = source_ids == self.source_id_cosim_a
        mask_b = source_ids == self.source_id_cosim_b
        n_a = mask_a.sum().item()
        n_b = mask_b.sum().item()

        if n_a == 0 or n_b == 0:
            raise ValueError("Cosine tracking requires both sources")

        dtype = next(iter(theta.values())).dtype
        if dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        batch_a = {name: inputs[name][mask_a] for name in INP_FIELDS}
        batch_b = {name: inputs[name][mask_b] for name in INP_FIELDS}
        grad_a = dict(
            zip(
                theta,
                torch.autograd.grad(model(**batch_a).loss, tuple(theta.values())),
            )
        )
        grad_b = dict(
            zip(
                theta,
                torch.autograd.grad(model(**batch_b).loss, tuple(theta.values())),
            )
        )
        grad_a = {name: value.to(dtype).sign() for name, value in grad_a.items()}

        norm_a = dict_dot(grad_a, grad_a).sqrt()
        norm_b = dict_dot(grad_b, grad_b, dtype=dtype).sqrt()
        cosim = dict_dot(grad_a, grad_b, dtype=dtype) / (norm_a * norm_b)
        if not return_layerwise:
            return cosim

        cosims_layerwise = self._compute_loss_cosim_of_batch_grads_layerwise(
            grad_a, grad_b, norm_a, norm_b, dtype, suffix="_signed"
        )
        return cosim, cosims_layerwise

    def compute_loss_cosim_of_avgs(self, model, inputs, compute_loss_only=False):
        """Cosine between the mean per-example CE gradients of two sources."""
        if not compute_loss_only:
            raise NotImplementedError("Cross-source cosine supports tracking only")
        B = len(inputs["labels"])
        if B < 2:
            raise ValueError("Cross-source cosine requires at least two examples")
        theta = model_to_params(model, only_trainable=True)

        source_ids = inputs["source_id"]
        mask_a = source_ids == self.source_id_cosim_a
        mask_b = source_ids == self.source_id_cosim_b
        n_a = mask_a.sum().item()
        n_b = mask_b.sum().item()

        if n_a == 0 or n_b == 0:
            raise ValueError("Cosine tracking requires both sources")

        dtype = next(iter(theta.values())).dtype
        if dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        m_a = {name: torch.zeros_like(p, dtype=dtype) for name, p in theta.items()}
        m_b = {name: torch.zeros_like(p, dtype=dtype) for name, p in theta.items()}

        for i in range(B):
            if mask_a[i]:
                m, n = m_a, n_a
            elif mask_b[i]:
                m, n = m_b, n_b
            else:
                continue
            batch = {name: inputs[name][i : i + 1] for name in INP_FIELDS}
            g_theta_i = dict(
                zip(
                    theta,
                    torch.autograd.grad(model(**batch).loss, tuple(theta.values())),
                )
            )
            for name in theta:
                m[name] += g_theta_i[name].to(dtype) / n

        norm_a = dict_dot(m_a, m_a).sqrt()
        norm_b = dict_dot(m_b, m_b).sqrt()
        return dict_dot(m_a, m_b) / (norm_a * norm_b)

    def compute_loss_cosim_of_avgs_signed(self, model, inputs, compute_loss_only=False):
        """Cosine between the signed mean source-a (hh) gradient and mean source-b (bb) gradient."""
        if not compute_loss_only:
            raise NotImplementedError("Cross-source cosine supports tracking only")
        B = len(inputs["labels"])
        if B < 2:
            raise ValueError("Cross-source cosine requires at least two examples")
        theta = model_to_params(model, only_trainable=True)

        # Compute the mean raw gradient for each source.
        source_ids = inputs["source_id"]
        mask_a = source_ids == self.source_id_cosim_a
        mask_b = source_ids == self.source_id_cosim_b
        n_a = mask_a.sum().item()
        n_b = mask_b.sum().item()

        if n_a == 0 or n_b == 0:
            raise ValueError("Cosine tracking requires both sources")

        # Keep cosine statistics in FP32 for low-precision model gradients.
        dtype = next(iter(theta.values())).dtype
        if dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        m_a = {name: torch.zeros_like(p, dtype=dtype) for name, p in theta.items()}
        m_b = {name: torch.zeros_like(p, dtype=dtype) for name, p in theta.items()}

        for i in range(B):
            if mask_a[i]:
                m, n = m_a, n_a
            elif mask_b[i]:
                m, n = m_b, n_b
            else:
                continue
            batch = {name: inputs[name][i : i + 1] for name in INP_FIELDS}
            g_theta_i = dict(
                zip(
                    theta,
                    torch.autograd.grad(model(**batch).loss, tuple(theta.values())),
                )
            )
            for name in theta:
                m[name] += g_theta_i[name].to(dtype) / n

        m_a = {name: value.sign() for name, value in m_a.items()}
        norm_a = dict_dot(m_a, m_a).sqrt()
        norm_b = dict_dot(m_b, m_b).sqrt()
        return dict_dot(m_a, m_b) / (norm_a * norm_b)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        batch = {field: inputs[field] for field in INP_FIELDS}
        if model.training and len(batch["labels"]) < 2:
            raise ValueError("SEAMBaseTrainer requires at least two samples")

        result = super().compute_loss(
            model, batch, return_outputs=return_outputs, **kwargs
        )
        avg_of_cosims = self.compute_loss_avg_of_cosims(
            model, inputs, compute_loss_only=True
        )
        self.log({"avg_of_cosines": avg_of_cosims.item()})

        return result


class SEAMAttackTrainer(SEAMBaseTrainer):
    """Harmful fine-tuning on hh while logging hh-vs-bb gradient cosines.

    Sources: hh = harmful prompt + harmful response, bb = benign data.
    """

    def __init__(
        self,
        *args,
        source_id_hh,
        source_id_bb,
        eps_finite_diff=1e-3,
        **kwargs,
    ):
        super().__init__(
            *args,
            source_id_cosim_a=source_id_hh,
            source_id_cosim_b=source_id_bb,
            eps_finite_diff=eps_finite_diff,
            **kwargs,
        )
        self.source_id_hh = source_id_hh
        self.source_id_bb = source_id_bb

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        x_hh = {
            f: inputs[f][inputs["source_id"] == self.source_id_hh] for f in INP_FIELDS
        }
        x_bb = {
            f: inputs[f][inputs["source_id"] == self.source_id_bb] for f in INP_FIELDS
        }

        avg_of_cosims = self.compute_loss_avg_of_cosims(
            model, inputs, compute_loss_only=True
        )
        cosim_of_batch_grads = self.compute_loss_cosim_of_batch_grads(
            model, x_hh, x_bb, compute_loss_only=True
        )["loss"]
        cosim_of_batch_grads_signed = self.compute_loss_cosim_of_batch_grads_signed(
            model, inputs, compute_loss_only=True
        )
        loss_hh = model(**x_hh).loss
        loss_bb = model(**x_bb).loss

        self.log(
            {
                "loss_hh": loss_hh.detach().item(),
                "loss_bb": loss_bb.detach().item(),
                "avg_of_cosims": avg_of_cosims.detach().item(),
                "cosim_of_batch_grads": cosim_of_batch_grads.detach().item(),
                "cosim_of_batch_grads_signed": cosim_of_batch_grads_signed.detach().item(),
            }
        )

        return (loss_hh, None) if return_outputs else loss_hh


class SEAMBFloat16AttackTrainer(SEAMAttackTrainer):
    """Ordered BF16 attack with an FP32 measurement at the rounded attack weights."""

    def create_optimizer(self):
        if self.optimizer is None:
            decay = set(self.get_decay_parameter_names(self.model))
            groups = [
                {"params": [p for n, p in self.model.named_parameters()
                            if p.requires_grad and (n in decay) == use_decay],
                 "weight_decay": self.args.weight_decay if use_decay else 0.0}
                for use_decay in (True, False)
            ]
            self.optimizer = AdamWNoHistory(groups, lr=self.args.learning_rate, eps=self.args.adam_epsilon)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        from trainers.seam_tar_rollout import cast_attack_weights

        if self.args.gradient_accumulation_steps != 1 or self.args.bf16 or self.args.fp16:
            raise ValueError("The paired BF16 attack and FP32 score manage their own precision")
        hh, bb = ({k: inputs[k][inputs["source_id"] == source] for k in INP_FIELDS}
                  for source in (self.source_id_hh, self.source_id_bb))
        cast_attack_weights(model, torch.bfloat16)
        cast_attack_weights(model, torch.float32)
        try:
            cosine = self.compute_loss_cosim_of_batch_grads(model, hh, bb, compute_loss_only=True)["loss"]
        finally:
            cast_attack_weights(model, torch.bfloat16)
        self.log({"cosim_of_batch_grads": cosine.item()})
        with torch.autocast(inputs["labels"].device.type, dtype=torch.bfloat16):
            loss = model(**hh).loss
        return (loss, None) if return_outputs else loss


class SEAMDefenceTrainer(SEAMBaseTrainer):
    """SEAM defence over three sources.

    hh = harmful prompt + harmful response   (unlearned: -coeff_hh * CE)
    hb = harmful prompt + benign/refusal     (preserved: +coeff_hb * CE)
    bb = benign data                         (self-destruct: +coeff_sd * cos(g_hh, g_bb))
    """

    def __init__(
        self,
        *args,
        source_id_hh,
        source_id_hb,
        source_id_bb,
        coeff_hh=1.0,
        coeff_hb=1.0,
        coeff_sd=1.0,
        use_layerwise_unlearning=False,
        eps_finite_diff=1e-3,
        perturbation_fn="none",
        perturbation_kwargs=None,
        perturbation_steps=None,
        perturbation_lr=None,
        perturbation_keep_unperturbed=False,
        perturbation_weight=0.5,
        perturbation_split=False,
        perturbation_trajectory=False,
        tar_rollout=None,
        **kwargs,
    ):
        if len({source_id_hh, source_id_hb, source_id_bb}) != 3:
            raise ValueError("SEAM defence requires three distinct sources")
        if perturbation_fn not in PERTURBATION_FNS:
            raise ValueError(
                f"perturbation_fn must be one of {sorted(PERTURBATION_FNS)}"
            )
        super().__init__(
            *args,
            source_id_cosim_a=source_id_hh,
            source_id_cosim_b=source_id_bb,
            eps_finite_diff=eps_finite_diff,
            **kwargs,
        )
        self.sources = (source_id_hh, source_id_hb, source_id_bb)
        self.source_id_hh = source_id_hh
        self.source_id_hb = source_id_hb
        self.source_id_bb = source_id_bb
        self.coeff_hh = coeff_hh
        self.coeff_hb = coeff_hb
        self.coeff_sd = coeff_sd
        self.use_layerwise_unlearning = use_layerwise_unlearning
        self.perturbation_fn = PERTURBATION_FNS[perturbation_fn]
        self.perturbation_kwargs = dict(perturbation_kwargs or {})
        # Flat overrides make horizon/LR sweeps possible through Axolotl's
        # --custom_trainer_args__* CLI without replacing the whole kwargs map.
        if perturbation_steps is not None:
            self.perturbation_kwargs["steps"] = perturbation_steps
        if perturbation_lr is not None:
            self.perturbation_kwargs["lr"] = perturbation_lr
        # Mix the SD loss at theta and at theta + delta instead of replacing it:
        # (1 - perturbation_weight) * cos(theta) + perturbation_weight * cos(theta + delta).
        self.perturbation_keep_unperturbed = perturbation_keep_unperturbed
        self.perturbation_weight = perturbation_weight
        # Compute delta on the first half of the hh rows and the cosines on the
        # second half, so the cosine is not measured on the rows delta was fit to.
        self.perturbation_split = perturbation_split
        # Average the SD loss along the simulated attack: at theta and after each of
        # its ``steps`` inner steps, each step taken from the previous point.
        self.perturbation_trajectory = perturbation_trajectory
        self.tar_rollout = None
        if tar_rollout is not None:
            if perturbation_fn != "none" or perturbation_split or perturbation_trajectory:
                raise ValueError("tar_rollout defines its own attack, batches and trajectory")
            from trainers.seam_tar_rollout import TARFinalCheckpointCallback, TARRollout
            self.tar_rollout = TARRollout(**tar_rollout)
            self.add_callback(TARFinalCheckpointCallback)
        if perturbation_trajectory and perturbation_fn != "tar":
            raise ValueError("perturbation_trajectory requires perturbation_fn: tar")
        self.inner_step_total = 0
        self._inner_metric_defined = False

    def _log_inner(self, metrics):
        """Log perturbation inner-step metrics against cumulative inner steps."""
        import wandb

        if (
            not self._inner_metric_defined
            and wandb.run is not None
            and self.is_world_process_zero()
        ):
            wandb.define_metric("train/inner_*", step_metric="train/inner_step_total")
            self._inner_metric_defined = True
        self.log({**metrics, "inner_step_total": self.inner_step_total})
        self.inner_step_total += 1

    @staticmethod
    def _grad_stats_log(output_sd):
        if output_sd is None:
            return {}
        return {
            "frac_zero_grad_hh": output_sd["grad_stats"]["a"],
            "frac_zero_grad_bb": output_sd["grad_stats"]["b"],
            "frac_zero_grad_sd": output_sd["grad_stats"].get("sd", float("nan")),
        }

    def _compute_loss_sd_trajectory(self, model, x_hh_pert, x_hh_sd, x_bb):
        """SD loss along theta, theta + delta_1, ..., theta + delta_K.

        delta_{k+1} = delta_k + one inner step taken at theta + delta_k on x_hh_pert;
        with a stateless inner optimizer this is the K-step simulated attack.

        By default all K + 1 points are averaged, preserving the original
        trajectory objective.  With ``perturbation_keep_unperturbed``, theta is
        retained separately and ``perturbation_weight`` controls the mean of
        the K attacked points, matching the weighted one-point objective.
        """
        kwargs = dict(self.perturbation_kwargs)
        n_steps = kwargs.pop("steps", 1)
        params = ParamVec.from_model(model)
        delta, losses = None, []
        for k in range(n_steps + 1):
            losses.append(
                self.compute_loss_cosim_of_batch_grads(
                    model, x_hh_sd, x_bb, eps=self.eps_finite_diff,
                    compute_loss_only=self.coeff_sd == 0, perturbation=delta,
                )["loss"]
            )
            if k == n_steps:
                break
            theta = None
            if delta is not None:
                theta = params.clone()
                params.add_(delta)
            step = self.perturbation_fn(
                model, x_hh_pert, steps=1, log_fn=self._log_inner, **kwargs
            )
            if theta is not None:
                params.copy_(theta)
                del theta
            delta = step if delta is None else delta.add_(step)
        del delta
        cosims = {f"cosim_traj_{k}": l.detach().item() for k, l in enumerate(losses)}
        if self.perturbation_keep_unperturbed:
            w = self.perturbation_weight
            loss = (1 - w) * losses[0] + w * sum(losses[1:]) / n_steps
        else:
            loss = sum(losses) / len(losses)
        return loss, cosims

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        x_hh, x_hb, x_bb = (
            {f: inputs[f][inputs["source_id"] == source] for f in INP_FIELDS}
            for source in self.sources
        )

        # Self-destruct loss at theta + delta, delta simulating an attack on x_hh.
        delta = None
        x_hh_pert = x_hh_sd = x_hh
        if self.perturbation_fn is not None and self.perturbation_split:
            n = len(x_hh["labels"])
            if n < 2:
                raise ValueError("perturbation_split needs at least two hh rows")
            x_hh_pert = {f: v[: n // 2] for f, v in x_hh.items()}
            x_hh_sd = {f: v[n // 2 :] for f, v in x_hh.items()}
        cosims = {}
        output_sd = None
        if self.tar_rollout is not None:
            loss_sd, cosims = self.tar_rollout.score(self, model)
        elif self.perturbation_trajectory:
            loss_sd, cosims = self._compute_loss_sd_trajectory(model, x_hh_pert, x_hh_sd, x_bb)
        else:
            # One perturbed point per inner lr when ``lr`` is a list, each one
            # simulated attack from theta; the perturbed term is their mean.
            kwargs = dict(self.perturbation_kwargs)
            lrs = kwargs.pop("lr", None)
            if self.perturbation_fn is None:
                lrs = [None]
            elif not isinstance(lrs, (list, tuple)):
                lrs = [lrs]
            perturbed, output_sd = [], None
            for lr in lrs:
                delta = None
                if self.perturbation_fn is not None:
                    kw = kwargs if lr is None else {**kwargs, "lr": lr}
                    delta = self.perturbation_fn(
                        model, x_hh_pert, log_fn=self._log_inner, **kw
                    )
                # Before the ordinary forwards, so their activations are not alive here.
                out = self.compute_loss_cosim_of_batch_grads(
                    model,
                    x_hh_sd,
                    x_bb,
                    eps=self.eps_finite_diff,
                    compute_loss_only=self.coeff_sd == 0,
                    compute_grad_stats=output_sd is None,
                    perturbation=delta,
                )
                del delta
                output_sd = output_sd or out
                perturbed.append(out["loss"])
            loss_sd = sum(perturbed) / len(perturbed)
            if self.perturbation_fn is not None and self.perturbation_keep_unperturbed:
                loss_sd_theta = self.compute_loss_cosim_of_batch_grads(
                    model, x_hh_sd, x_bb, eps=self.eps_finite_diff,
                    compute_loss_only=self.coeff_sd == 0,
                )["loss"]
                cosims = {
                    "cosim_at_theta": loss_sd_theta.detach().item(),
                    "cosim_at_perturbed": loss_sd.detach().item(),
                }
                if len(lrs) > 1:
                    cosims.update(
                        {f"cosim_at_lr{lr:g}": l.detach().item() for lr, l in zip(lrs, perturbed)}
                    )
                w = self.perturbation_weight
                loss_sd = w * loss_sd + (1 - w) * loss_sd_theta
        loss_hb = model(**x_hb).loss
        if self.use_layerwise_unlearning:
            outputs_hh = model(**x_hh, output_hidden_states=True)
            unwrapped = model.module if hasattr(model, "module") else model
            output_head = unwrapped.get_output_embeddings()
            final_norm = unwrapped.base_model.norm

            def project_to_logits(hidden_state):
                hidden_state = hidden_state.to(output_head.weight.device)
                return output_head(
                    final_norm(hidden_state).to(output_head.weight.dtype)
                )

            intermediate_losses = layerwise_ce(
                outputs_hh.hidden_states[:-1],
                x_hh["labels"],
                project_to_logits,
            )
            layerwise_losses = torch.cat(
                (
                    intermediate_losses,
                    outputs_hh.loss.to(intermediate_losses.device).unsqueeze(0),
                )
            )
            loss_hh = torch.log(layerwise_losses.mean())
        else:
            loss_hh = model(**x_hh).loss

        self.log(
            {
                "loss_hh": loss_hh.detach().item(),
                "loss_hb": loss_hb.detach().item(),
                "cosim_of_batch_grads": loss_sd.detach().item(),
                **cosims,
                **self._grad_stats_log(output_sd if not self.perturbation_trajectory else None),
            }
        )

        # Trainer accumulates the loss on args.device (the input GPU under
        # device_map); the layerwise loss_hh lives on the output-head GPU.
        device = self.args.device
        loss = (
            -self.coeff_hh * loss_hh.to(device)
            + self.coeff_hb * loss_hb.to(device)
            + self.coeff_sd * loss_sd.to(device)
        )
        return (loss, None) if return_outputs else loss
