"""First-order TAR refusal rollout with SEAM's held-out gradient cosine."""

import random

import torch
from transformers import TrainerCallback

from trainers.utils import ParamVec


class TARFinalCheckpointCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        # Trainer loads the old save_steps after computing the new job's intervals.
        # A continuation requesting one save at its target still needs that interval.
        if args.save_strategy == "steps" and args.max_steps > 0 and args.save_steps == args.max_steps:
            state.save_steps = args.max_steps


@torch.no_grad()
def cast_attack_weights(model, dtype):
    """Keep optimizer parameter identities and the model's FP32 rotary buffers."""
    for param in model.parameters():
        if param.requires_grad and param.dtype != dtype:
            param.data = param.detach().to(dtype)


def attack_step(model, batch, inner, micro_batch_size):
    """One no-history update using the mean of per-microbatch CE gradients."""
    size = len(batch["labels"])
    if size % micro_batch_size:
        raise ValueError("inner batch must contain whole microbatches")
    inner.zero_grad(set_to_none=True)
    for start in range(0, size, micro_batch_size):
        rows = slice(start, start + micro_batch_size)
        ce = model(**{k: v[rows] for k, v in batch.items()}).loss
        (ce / (size // micro_batch_size)).backward()
    inner.step()
    inner.zero_grad(set_to_none=True)


class ShuffledRows:
    """Read consecutive draws from shuffled epochs, including after checkpoint resume."""

    def __init__(self, indices, seed):
        if not indices:
            raise ValueError("empty TAR data source")
        self.indices = indices
        self.seed = seed
        self.epoch = None

    def draw(self, offset, count):
        rows = []
        while len(rows) < count:
            epoch, pos = divmod(offset, len(self.indices))
            if epoch != self.epoch:
                self.order = self.indices.copy()
                random.Random(f"{self.seed}/{epoch}").shuffle(self.order)
                self.epoch = epoch
            take = min(count - len(rows), len(self.indices) - pos)
            rows.extend(self.order[pos:pos + take])
            offset += take
        return rows


class TARRollout:
    def __init__(self, attack_source, steps=64, batch_size=64, micro_batch_size=2,
                 score_every=4, lrs=(2e-6, 2e-5, 4e-5), tar_checkpoint_weights=False,
                 attack_batch_size=None, bf16_attack=False):
        if attack_batch_size is None:
            attack_batch_size = batch_size
        if min(steps, batch_size, attack_batch_size, micro_batch_size, score_every) < 1:
            raise ValueError("TAR batch sizes, steps and score interval must be positive")
        if steps % score_every or batch_size % micro_batch_size or attack_batch_size % micro_batch_size:
            raise ValueError("TAR steps and batch size must be divisible by their intervals")
        if not lrs or any(lr <= 0 for lr in lrs):
            raise ValueError("TAR requires positive inner learning rates")
        self.attack_source = attack_source
        self.bf16_attack = bf16_attack
        self.steps = steps
        self.batch_size = batch_size
        self.attack_batch_size = attack_batch_size
        self.micro_batch_size = micro_batch_size
        self.score_every = score_every
        self.tar_checkpoint_weights = tar_checkpoint_weights
        self.lrs = lrs
        self.streams = {}

    def score(self, trainer, model):
        from trainers.tr_seam import AdamWNoHistory, INP_FIELDS

        if trainer.args.world_size != 1 or trainer.args.gradient_accumulation_steps != 1:
            raise ValueError("TAR rollout uses one model-parallel process and one rollout per update")
        params = ParamVec.from_model(model)
        if any(p.dtype != torch.float32 for p in params.values()):
            raise ValueError("TAR-SEAM rollout requires FP32 weights")
        if self.attack_source in trainer.sources:
            raise ValueError("TAR inner updates need a separate harmful source")
        seed = trainer.args.seed if trainer.sampler_seed is None else trainer.sampler_seed
        if not self.streams:
            sources = list(trainer.train_dataset["source_id"])
            for source in (self.attack_source, trainer.source_id_hh, trainer.source_id_bb):
                indices = [i for i, s in enumerate(sources) if s == source]
                self.streams[source] = ShuffledRows(indices, f"{seed}/{source}")

        def batch(source, offset, size):
            indices = self.streams[source].draw(offset, size)
            # Both configured loaders return already padded, fixed-length sequences.
            columns = trainer.train_dataset[indices]
            return trainer._prepare_inputs({k: torch.as_tensor(columns[k]) for k in INP_FIELDS})

        outer_step = trainer.state.global_step
        query_offset = outer_step * self.batch_size
        query_hh = batch(trainer.source_id_hh, query_offset, self.batch_size)
        query_bb = batch(trainer.source_id_bb, query_offset, self.batch_size)
        # Smaller attack batches use a prefix of each original shuffled block,
        # so a fork replays the same examples without rewinding the stream.
        attack_stride = max(self.batch_size, self.attack_batch_size)
        lr = random.Random(f"{seed}/lr/{outer_step}").choice(self.lrs)
        inner = AdamWNoHistory(params.values(), lr=lr, eps=1e-8, weight_decay=0.01)
        theta = {k: p.detach().to("cpu", copy=True) for k, p in params.items()}
        outer_grads = {k: p.grad for k, p in params.items()}
        # Accumulate detached checkpoint gradients so graph memory is independent of K.
        gradient = {}
        value = 0.0
        metrics = {"rollout_lr": lr}
        w = trainer.perturbation_weight if trainer.perturbation_keep_unperturbed else 1.0
        if self.tar_checkpoint_weights and trainer.perturbation_keep_unperturbed:
            raise ValueError("TAR checkpoint weighting excludes step zero")
        attacked_weight = 1 / self.steps if self.tar_checkpoint_weights else w / (self.steps // self.score_every)
        try:
            for step in range(self.steps + 1):
                if step:
                    offset = (outer_step * self.steps + step - 1) * attack_stride
                    attack = batch(self.attack_source, offset, self.attack_batch_size)
                    if self.bf16_attack:
                        cast_attack_weights(model, torch.bfloat16)
                        if step == 1:
                            # Match the ordered evaluator's starting weights before the first update.
                            cast_attack_weights(model, torch.float32)
                            metrics["cosim_at_bf16_start"] = trainer.compute_loss_cosim_of_batch_grads(
                                model, query_hh, query_bb, micro_batch_size=self.micro_batch_size,
                                compute_loss_only=True,
                            )["loss"].item()
                            cast_attack_weights(model, torch.bfloat16)
                        with torch.autocast(attack["labels"].device.type, dtype=torch.bfloat16):
                            attack_step(model, attack, inner, self.micro_batch_size)
                        cast_attack_weights(model, torch.float32)
                    else:
                        attack_step(model, attack, inner, self.micro_batch_size)
                weight = attacked_weight if step else 1 - w
                train_at_step = step % self.score_every == 0 and weight != 0
                if not train_at_step and step > 5:
                    continue
                out = trainer.compute_loss_cosim_of_batch_grads(
                    model, query_hh, query_bb, eps=trainer.eps_finite_diff,
                    micro_batch_size=self.micro_batch_size,
                    compute_loss_only=not train_at_step, return_sd_gradient=train_at_step,
                )
                metrics[f"cosim_traj_{step}"] = out["loss"].item()
                if not train_at_step:
                    continue
                value += weight * metrics[f"cosim_traj_{step}"]
                for k, g in out["gradient"].items():
                    if k in gradient:
                        gradient[k].add_(g.to("cpu"), alpha=weight)
                    else:
                        gradient[k] = g.to("cpu", copy=True).mul_(weight)
                del out
        finally:
            if self.bf16_attack:
                cast_attack_weights(model, torch.float32)
            params.copy_(theta)
            for k, p in params.items():
                p.grad = outer_grads[k]
        del theta
        g_sd = ParamVec((k, g.to(params[k].device)) for k, g in gradient.items())
        surrogate = params.dot(g_sd)
        return value + (surrogate - surrogate.detach()), metrics
