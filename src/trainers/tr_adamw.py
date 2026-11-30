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
