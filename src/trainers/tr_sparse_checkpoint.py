"""Trainer that materializes only selected checkpoint steps."""

from axolotl.core.trainers.base import AxolotlTrainer


def parse_checkpoint_steps(value) -> set[int]:
    if isinstance(value, str):
        steps = {int(step.strip()) for step in value.split(",") if step.strip()}
    else:
        steps = {int(step) for step in value}
    if not steps or min(steps) <= 0:
        raise ValueError("checkpoint_steps must contain positive integers")
    return steps


class SparseCheckpointTrainer(AxolotlTrainer):
    def __init__(self, *args, checkpoint_steps="5,10,50,100", **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoint_steps = parse_checkpoint_steps(checkpoint_steps)

    def _save_checkpoint(self, model, trial, **kwargs):
        if self.state.global_step in self.checkpoint_steps:
            return super()._save_checkpoint(model, trial, **kwargs)
        return None
