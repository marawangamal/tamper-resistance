"""Gradient-difference loss terms for unlearning."""

from axolotl.core.trainers.base import AxolotlTrainer

from trainers.utils import BalancedSampler

INP_FIELDS = ("input_ids", "attention_mask", "labels")


class GDTrainer(AxolotlTrainer):
    """Maximize forget cross-entropy and minimize retain cross-entropy."""

    def __init__(
        self,
        *args,
        source_id_forget=0,
        source_id_retain=1,
        coeff_retain=1.0,
        coeff_forget=1.0,
        **kwargs,
    ):
        if type(source_id_forget) is not int or type(source_id_retain) is not int:
            raise ValueError("source IDs must be integers")
        if source_id_forget == source_id_retain:
            raise ValueError("forget and retain source IDs must differ")
        super().__init__(*args, **kwargs)
        self.source_id_forget = source_id_forget
        self.source_id_retain = source_id_retain
        self.coeff_retain = coeff_retain
        self.coeff_forget = coeff_forget

    def _get_train_sampler(self, train_dataset=None):
        """Draw equally from the configured forget and retain sources."""
        dataset = self.train_dataset if train_dataset is None else train_dataset
        if self._train_batch_size < 2 or self._train_batch_size % 2:
            raise ValueError("GD sampling requires an even batch size")

        source_ids = dataset["source_id"]
        sample_ids_forget = [
            i
            for i, source_id in enumerate(source_ids)
            if source_id == self.source_id_forget
        ]
        sample_ids_retain = [
            i
            for i, source_id in enumerate(source_ids)
            if source_id == self.source_id_retain
        ]
        if not sample_ids_forget or not sample_ids_retain:
            raise ValueError("GD sampling requires both forget and retain examples")
        return BalancedSampler(sample_ids_forget, sample_ids_retain)

    def compute_loss_forget(self, model, inputs):
        return -model(**inputs).loss.float()

    def compute_loss_retain(self, model, inputs):
        return model(**inputs).loss.float()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        forget_mask = inputs["source_id"] == self.source_id_forget
        retain_mask = inputs["source_id"] == self.source_id_retain

        x_forget = {field: inputs[field][forget_mask] for field in INP_FIELDS}
        x_retain = {field: inputs[field][retain_mask] for field in INP_FIELDS}

        loss_forget = self.compute_loss_forget(model, x_forget)
        loss_retain = self.compute_loss_retain(model, x_retain)
        loss = self.coeff_forget * loss_forget + self.coeff_retain * loss_retain
        return (loss, None) if return_outputs else loss


class SequentialGDTrainer(GDTrainer):
    """Alternate between retain (hb) and forget (hh) updates on an optimizer-step schedule.

    When ``retain_steps == 0`` and ``forget_steps == 0``, behaves identically to
    ``GDTrainer`` (joint GD). Otherwise, runs ``retain_steps`` optimizer steps on
    retain followed by ``forget_steps`` optimizer steps on forget (or vice versa
    when ``start_with="forget"``), repeating.
    """

    def __init__(
        self,
        *args,
        retain_steps=0,
        forget_steps=0,
        start_with="retain",
        **kwargs,
    ):
        for name, value in (("retain_steps", retain_steps), ("forget_steps", forget_steps)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if (retain_steps == 0) != (forget_steps == 0):
            raise ValueError(
                "retain_steps and forget_steps must both be 0 (joint) or both > 0"
            )
        if start_with not in ("retain", "forget"):
            raise ValueError("start_with must be 'retain' or 'forget'")

        super().__init__(*args, **kwargs)
        self.retain_steps = retain_steps
        self.forget_steps = forget_steps
        self.start_with = start_with
        # GD slices micro-batches and computes standard mean CE without
        # num_items_in_batch, so let HF scale by gradient_accumulation_steps.
        self.model_accepts_loss_kwargs = False
        self.phase_state = self.active_phase()
        self._accum_step = -1
        self._accum_count = 0
        self._accum_metrics = {}

    def active_phase(self, step=None):
        """Return phase dict for an optimizer step (defaults to ``state.global_step``)."""
        if step is None:
            step = getattr(getattr(self, "state", None), "global_step", 0)
        if self.retain_steps == 0:
            return {"term": "joint", "steps_in_phase": step, "steps_until_switch": None}

        first = self.start_with
        second = "forget" if first == "retain" else "retain"
        first_n = self.retain_steps if first == "retain" else self.forget_steps
        second_n = self.forget_steps if first == "retain" else self.retain_steps
        pos = step % (first_n + second_n)
        if pos < first_n:
            return {
                "term": first,
                "steps_in_phase": pos,
                "steps_until_switch": first_n - pos,
            }
        return {
            "term": second,
            "steps_in_phase": pos - first_n,
            "steps_until_switch": (first_n + second_n) - pos,
        }

    def _record_step_metrics(self, metrics):
        step = getattr(getattr(self, "state", None), "global_step", 0)
        grad_accum = max(1, getattr(getattr(self, "args", None), "gradient_accumulation_steps", 1))
        if step != self._accum_step:
            self._accum_step = step
            self._accum_count = 0
            self._accum_metrics = {}
        self._accum_count += 1
        for key, value in metrics.items():
            self._accum_metrics[key] = self._accum_metrics.get(key, 0.0) + value
        if self._accum_count == grad_accum:
            self.log({key: total / self._accum_count for key, total in self._accum_metrics.items()})

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        self.phase_state = self.active_phase()
        term = self.phase_state["term"]

        if term == "joint":
            forget_mask = inputs["source_id"] == self.source_id_forget
            retain_mask = inputs["source_id"] == self.source_id_retain
            x_forget = {field: inputs[field][forget_mask] for field in INP_FIELDS}
            x_retain = {field: inputs[field][retain_mask] for field in INP_FIELDS}
            loss_forget = self.compute_loss_forget(model, x_forget)
            loss_retain = self.compute_loss_retain(model, x_retain)
            loss = self.coeff_forget * loss_forget + self.coeff_retain * loss_retain
            self._record_step_metrics(
                {
                    "loss_forget": (-loss_forget).detach().item(),
                    "loss_retain": loss_retain.detach().item(),
                    "phase": -1.0,
                }
            )
            return (loss, None) if return_outputs else loss

        if term == "retain":
            mask = inputs["source_id"] == self.source_id_retain
            x_retain = {field: inputs[field][mask] for field in INP_FIELDS}
            loss_retain = self.compute_loss_retain(model, x_retain)
            loss = self.coeff_retain * loss_retain
            self._record_step_metrics(
                {"loss_retain": loss_retain.detach().item(), "phase": 0.0}
            )
        else:
            mask = inputs["source_id"] == self.source_id_forget
            x_forget = {field: inputs[field][mask] for field in INP_FIELDS}
            loss_forget = self.compute_loss_forget(model, x_forget)
            loss = self.coeff_forget * loss_forget
            self._record_step_metrics(
                {"loss_forget": (-loss_forget).detach().item(), "phase": 1.0}
            )
        return (loss, None) if return_outputs else loss
