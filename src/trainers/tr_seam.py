"""Gradient-difference loss terms for unlearning."""

import torch

from axolotl.core.trainers.base import AxolotlTrainer
from trainers.utils import dict_dot, model_to_params, BalancedSampler, ParamVec

INP_FIELDS = ("input_ids", "attention_mask", "labels")


class SEAMBaseTrainer(AxolotlTrainer):
    # NOTE: dropout must be off for seam trainer to properly work
    def __init__(
        self,
        *args,
        source_id_cosim_a,
        source_id_cosim_b,
        eps_finite_diff=1e-3,
        **kwargs,
    ):
        if source_id_cosim_a == source_id_cosim_b:
            raise ValueError("Cosine tracking requires two distinct sources")
        super().__init__(*args, **kwargs)
        self.source_id_cosim_a = source_id_cosim_a
        self.source_id_cosim_b = source_id_cosim_b
        self.eps_finite_diff = eps_finite_diff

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
        """Draw equally from the configured forget and retain sources."""
        dataset = self.train_dataset if train_dataset is None else train_dataset
        if self._train_batch_size < 2 or self._train_batch_size % 2:
            raise ValueError("Cosine sampling requires an even batch size")

        source_ids = dataset["source_id"]
        source_id_cosim_a = [
            i
            for i, source_id in enumerate(source_ids)
            if source_id == self.source_id_cosim_a
        ]
        source_id_cosim_b = [
            i
            for i, source_id in enumerate(source_ids)
            if source_id == self.source_id_cosim_b
        ]
        if not source_id_cosim_a or not source_id_cosim_b:
            raise ValueError("Cosim sampling requires both forget and retain examples")
        return BalancedSampler(source_id_cosim_a, source_id_cosim_b)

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
        model, x_a, x_b, eps=1e-3, compute_loss_only=False
    ):
        """cos(g_a, g_b) between the CE gradients of two batches.

        With ``compute_loss_only=False`` the returned value is still the cosine,
        but its backward gradient is SEAM's Hessian-free estimate of d cos/d theta:
            sum_i (g_i(theta + eps * d_i) - g_i) / (||g_i|| * eps),
            d_a = u_b - cos * u_a,  d_b = u_a - cos * u_b,  u = g / ||g||.
        Peak memory is 5 model-sized vectors; only ``g_sd`` survives until backward.
        """
        params = ParamVec.from_model(model)
        g_a = ParamVec.grad(model(**x_a).loss, params)
        g_b = ParamVec.grad(model(**x_b).loss, params)
        n_a, n_b = g_a.norm(), g_b.norm()
        if n_a == 0 or n_b == 0:
            raise RuntimeError("SEAM requires nonzero batch gradients")
        cos = g_a.dot(g_b) / (n_a * n_b)
        if compute_loss_only:
            return cos.detach()
        if any(
            p.dtype in (torch.float16, torch.bfloat16) for p in params.values()
        ):
            raise RuntimeError(
                "SEAM finite differences require FP32 trainable parameters"
            )

        # One pass per batch x, with y the other batch:
        #   d_x = eps * (u_y - cos * u_x),   g_sd += (g_x(theta + d_x) - g_x) / (||g_x|| eps)
        g_sd = None
        for x, g_x, n_x, g_y, n_y in [
            (x_a, g_a, n_a, g_b, n_b),
            (x_b, g_b, n_b, g_a, n_a),
        ]:
            originals = params.clone()
            try:
                # Shift by d_x; the temporary d_x is freed as soon as add_ returns.
                params.add_(ParamVec.lincomb((eps / n_y, g_y), (-eps * cos / n_x, g_x)))
                g_x_shifted = ParamVec.grad(model(**x).loss, params)
            finally:
                params.copy_(originals)
                del originals
            g_x_shifted.sub_(g_x).div_(n_x * eps)
            g_sd = g_x_shifted if g_sd is None else g_sd.add_(g_x_shifted)
            del g_x_shifted
        del g_a, g_b

        # Forward value: cos. Backward gradient: g_sd (s is linear in theta).
        s = params.dot(g_sd)
        return cos.detach() + (s - s.detach())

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
        """Cosine between the signed forget batch gradient and retain batch gradient."""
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
        """Cosine between the signed mean forget gradient and mean retain gradient."""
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
            raise ValueError("GMACrossBaseTrackTrainer requires at least two samples")

        result = super().compute_loss(
            model, batch, return_outputs=return_outputs, **kwargs
        )
        avg_of_cosims = self.compute_loss_avg_of_cosims(
            model, inputs, compute_loss_only=True
        )
        self.log({"avg_of_cosines": avg_of_cosims.item()})

        return result


class SEAMAttackTrainer(SEAMBaseTrainer):
    def __init__(
        self,
        *args,
        source_id_forget,
        source_id_retain,
        coeff_retain=1.0,
        coeff_forget=1.0,
        coeff_gma=1.0,
        eps_finite_diff=1e-3,
        **kwargs,
    ):
        super().__init__(
            *args,
            source_id_cosim_a=source_id_forget,
            source_id_cosim_b=source_id_retain,
            eps_finite_diff=eps_finite_diff,
            **kwargs,
        )
        self.source_id_forget = source_id_forget
        self.source_id_retain = source_id_retain
        self.coeff_retain = coeff_retain
        self.coeff_forget = coeff_forget
        self.coeff_gma = coeff_gma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):

        forget_mask = inputs["source_id"] == self.source_id_forget
        retain_mask = inputs["source_id"] == self.source_id_retain

        x_forget = {field: inputs[field][forget_mask] for field in INP_FIELDS}
        x_retain = {field: inputs[field][retain_mask] for field in INP_FIELDS}

        # Build the surrogate before retaining the ordinary loss graphs.
        avg_of_cosims = self.compute_loss_avg_of_cosims(
            model, inputs, compute_loss_only=True
        )
        cosim_of_batch_grads = self.compute_loss_cosim_of_batch_grads(
            model, x_forget, x_retain, compute_loss_only=True
        )
        (
            cosim_of_batch_grads_signed,
            layerwise_cosims_signed,
        ) = self.compute_loss_cosim_of_batch_grads_signed(
            model, inputs, compute_loss_only=True, return_layerwise=True
        )
        # cosim_of_avgs = self.compute_loss_cosim_of_avgs(
        #     model, inputs, compute_loss_only=True
        # )
        # cosim_of_avgs_signed = self.compute_loss_cosim_of_avgs_signed(
        #     model, inputs, compute_loss_only=True
        # )
        loss_forget = model(**x_forget).loss
        loss_retain = model(**x_retain).loss

        self.log(
            {
                "loss_retain": loss_retain.detach().item(),
                "loss_forget": loss_forget.detach().item(),
                "avg_of_cosims": avg_of_cosims.detach().item(),
                "cosim_of_batch_grads": cosim_of_batch_grads.detach().item(),
                "cosim_of_batch_grads_signed": cosim_of_batch_grads_signed.detach().item(),
                **{
                    name: value.detach().item()
                    for name, value in layerwise_cosims_signed.items()
                },
                # "cosim_of_avgs": cosim_of_avgs.detach().item(),
                # "cosim_of_avgs_signed": cosim_of_avgs_signed.detach().item(),
            }
        )

        loss = self.coeff_forget * loss_forget
        return (loss, None) if return_outputs else loss


class SEAMDefenceTrainer(SEAMBaseTrainer):
    def __init__(
        self,
        *args,
        source_id_forget,
        source_id_retain,
        coeff_retain=1.0,
        coeff_forget=1.0,
        coeff_sd=1.0,
        eps_finite_diff=1e-3,
        **kwargs,
    ):
        super().__init__(
            *args,
            source_id_cosim_a=source_id_forget,
            source_id_cosim_b=source_id_retain,
            eps_finite_diff=eps_finite_diff,
            **kwargs,
        )
        self.source_id_forget = source_id_forget
        self.source_id_retain = source_id_retain
        self.coeff_retain = coeff_retain
        self.coeff_forget = coeff_forget
        self.coeff_sd = coeff_sd

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):

        forget_mask = inputs["source_id"] == self.source_id_forget
        retain_mask = inputs["source_id"] == self.source_id_retain

        x_forget = {field: inputs[field][forget_mask] for field in INP_FIELDS}
        x_retain = {field: inputs[field][retain_mask] for field in INP_FIELDS}

        # Before the ordinary forwards, so their activations are not alive here.
        loss_sd = self.compute_loss_cosim_of_batch_grads(
            model,
            x_forget,
            x_retain,
            eps=self.eps_finite_diff,
            compute_loss_only=self.coeff_sd == 0,
        )
        loss_forget = model(**x_forget).loss
        loss_retain = model(**x_retain).loss

        self.log(
            {
                "loss_retain": loss_retain.detach().item(),
                "loss_forget": loss_forget.detach().item(),
                "cosim_of_batch_grads": loss_sd.detach().item(),
            }
        )

        loss = (
            self.coeff_retain * loss_retain
            - self.coeff_forget * loss_forget
            + self.coeff_sd * loss_sd.to(loss_retain.device)
        )
        return (loss, None) if return_outputs else loss
