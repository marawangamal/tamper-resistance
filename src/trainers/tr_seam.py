"""Gradient-difference loss terms for unlearning."""

import torch

from axolotl.core.trainers.base import AxolotlTrainer
from trainers.utils import (
    BalancedSampler,
    ParamVec,
    dict_dot,
    get_adamw_update,
    layerwise_ce,
    model_to_params,
)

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
        # Sources drawn equally by the sampler; subclasses may add more.
        self.sources = (source_id_cosim_a, source_id_cosim_b)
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
        model,
        x_a,
        x_b,
        eps=1e-3,
        compute_loss_only=False,
        perturbation=None,
        compute_grad_stats=False,
        gmap_a=None,
        gmap_b=None,
    ):
        """cos(g_a, g_b) between the CE gradients of two batches.

        With ``compute_loss_only=False`` the returned value is still the cosine,
        but its backward gradient is SEAM's Hessian-free estimate of d cos/d theta:
            sum_i (g_i(theta + eps * d_i) - g_i) / (||g_i|| * eps),
            d_a = u_b - cos * u_a,  d_b = u_a - cos * u_b,  u = g / ||g||.
        Peak memory is 5 model-sized vectors; only ``g_sd`` survives until backward.

        ``perturbation`` (a ``ParamVec`` matching the trainable parameters) evaluates
        everything at ``theta + perturbation`` without differentiating through it;
        the weights are restored by subtraction (exact up to float rounding).

        Returns ``{"loss": ...}``; with ``compute_grad_stats`` also ``"grad_stats"``:
        the fraction of zero entries of g_a, g_b and (unless compute_loss_only) g_sd.
        """
        if (gmap_a is not None or gmap_b is not None) and not compute_loss_only:
            raise NotImplementedError("Mapped batch-gradient cosine supports tracking only")
        output = dict()
        params = ParamVec.from_model(model)
        if perturbation is not None:
            params.add_(perturbation)
        g_a = ParamVec.grad(model(**x_a).loss, params)
        g_b = ParamVec.grad(model(**x_b).loss, params)
        if gmap_a is not None:
            g_a = params.map(gmap_a, g_a)
        if gmap_b is not None:
            g_b = params.map(gmap_b, g_b)
        n_a, n_b = g_a.norm(), g_b.norm()
        if n_a == 0 or n_b == 0:
            raise RuntimeError("SEAM requires nonzero batch gradients")
        dot = g_a.dot(g_b)
        cos = dot / (n_a * n_b)
        if compute_grad_stats:
            output["grad_stats"] = {"a": g_a.frac_zero(), "b": g_b.frac_zero()}
        if compute_loss_only:
            if perturbation is not None:
                params.sub_(perturbation)
            output["loss"] = cos.detach()
            output["dot"] = dot.detach()
            output["norm_a"] = n_a.detach()
            output["norm_b"] = n_b.detach()
            return output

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
        if compute_grad_stats:
            output["grad_stats"]["sd"] = g_sd.frac_zero()
        del g_a, g_b
        if perturbation is not None:
            params.sub_(perturbation)

        # Forward value: cos. Backward gradient: g_sd (s is linear in theta).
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

        metrics = {
            "loss_hh": loss_hh.detach().item(),
            "loss_bb": loss_bb.detach().item(),
            "avg_of_cosims": avg_of_cosims.detach().item(),
            "cosim_of_batch_grads": cosim_of_batch_grads.detach().item(),
            "cosim_of_batch_grads_signed": cosim_of_batch_grads_signed.detach().item(),
        }
        optimizer = getattr(self, "optimizer", None)
        if hasattr(optimizer, "optimizer"):
            optimizer = optimizer.optimizer
        if isinstance(optimizer, torch.optim.AdamW):
            adamw_out = self.compute_loss_cosim_of_batch_grads(
                model,
                x_hh,
                x_bb,
                compute_loss_only=True,
                gmap_a=lambda p, g: get_adamw_update(p, g, optimizer),
            )
            metrics["cosim_of_batch_grads_adamw"] = adamw_out["loss"].item()
            metrics["dot_of_batch_grads_adamw"] = adamw_out["dot"].item()
            metrics["norm_adamw_delta"] = adamw_out["norm_a"].item()
            metrics["norm_g_bb"] = adamw_out["norm_b"].item()

        self.log(metrics)

        return (loss_hh, None) if return_outputs else loss_hh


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
        **kwargs,
    ):
        if len({source_id_hh, source_id_hb, source_id_bb}) != 3:
            raise ValueError("SEAM defence requires three distinct sources")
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

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        x_hh, x_hb, x_bb = (
            {f: inputs[f][inputs["source_id"] == source] for f in INP_FIELDS}
            for source in self.sources
        )

        # Before the ordinary forwards, so their activations are not alive here.
        output_sd = self.compute_loss_cosim_of_batch_grads(
            model,
            x_hh,
            x_bb,
            eps=self.eps_finite_diff,
            compute_loss_only=self.coeff_sd == 0,
            compute_grad_stats=True,
        )
        loss_sd = output_sd["loss"]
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
                "frac_zero_grad_hh": output_sd["grad_stats"]["a"],
                "frac_zero_grad_bb": output_sd["grad_stats"]["b"],
                "frac_zero_grad_sd": output_sd["grad_stats"].get("sd", float("nan")),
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
