"""Sequential (truly ordered) AxolotlTrainer without random DataLoader shuffling."""

from torch.utils.data import SequentialSampler

from axolotl.core.trainers.base import AxolotlTrainer


class SequentialAttackTrainer(AxolotlTrainer):
    """AxolotlTrainer that iterates over the training dataset in exact index order."""

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        return SequentialSampler(dataset)
