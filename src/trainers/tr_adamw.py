"""Memory-conscious AdamW trainer variants."""

import torch
from axolotl.core.trainers.base import AxolotlTrainer


class AdamWNoForeachTrainer(AxolotlTrainer):
    """Use PyTorch AdamW without its parameter-sized foreach temporaries."""

    @staticmethod
    def get_optimizer_cls_and_kwargs(args, model=None):
        optimizer_cls, optimizer_kwargs = (
            AxolotlTrainer.get_optimizer_cls_and_kwargs(args, model)
        )
        if optimizer_cls is not torch.optim.AdamW:
            raise ValueError("AdamWNoForeachTrainer requires optimizer: adamw_torch")
        optimizer_kwargs["foreach"] = False
        return optimizer_cls, optimizer_kwargs


def released_tar_linear_warmup_multiplier(step, warmup_steps, final_lr):
    """Reproduce TAR's released LambdaLR multiplier, including its LR-squared bug."""
    if step < warmup_steps:
        return final_lr * step / warmup_steps
    return 1.0


class AdamWNoForeachReleasedTARWarmupTrainer(AdamWNoForeachTrainer):
    """Use AdamW with the linear-warmup implementation released by TAR."""

    def create_scheduler(self, num_training_steps, optimizer=None):
        if optimizer is None:
            if self.optimizer is None:
                raise ValueError("Optimizer must be set before creating the scheduler")
            optimizer = self.optimizer
        if self.lr_scheduler is None:
            warmup_steps = self.args.get_warmup_steps(num_training_steps)
            final_lr = self.args.learning_rate
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lambda step: released_tar_linear_warmup_multiplier(
                    step,
                    warmup_steps,
                    final_lr,
                ),
            )
        return self.lr_scheduler
