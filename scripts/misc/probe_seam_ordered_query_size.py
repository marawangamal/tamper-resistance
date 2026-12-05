"""Score a fixed 64-example query per source and its four-example groups during an ordered attack."""

from functools import cached_property
from hashlib import sha256

import torch

from trainers.seam_tar_rollout import cast_attack_weights
from trainers.tr_seam import INP_FIELDS, SEAMBFloat16AttackTrainer


class OrderedQuerySizeProbe(SEAMBFloat16AttackTrainer):
    @cached_property
    def fixed_queries(self):
        source_ids = self.train_dataset["source_id"]
        queries = []
        digest = sha256()
        for source in (self.source_id_hh, self.source_id_bb):
            indices = [i for i, source_id in enumerate(source_ids) if source_id == source]
            # Steps 0 through 5 use the first 24 rows per source for the ordinary attack.
            indices = indices[64:128]
            if len(indices) != 64:
                raise ValueError("The probe requires at least 128 ordered examples per source")
            rows = self.train_dataset[indices]
            batch = {key: torch.as_tensor(rows[key]) for key in INP_FIELDS}
            for tensor in batch.values():
                digest.update(tensor.contiguous().numpy().tobytes())
            queries.append(self._prepare_inputs(batch))
        print(f"Fixed ordered query SHA256 {digest.hexdigest()}", flush=True)
        return queries

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self.state.global_step <= 5:
            counts = [(inputs["source_id"] == source).sum().item() for source in self.sources]
            if self.sampler_seed is not None or self.args.world_size != 1 or counts != [4, 4]:
                raise ValueError("The probe requires the ordered attack with four rows per source")
            hh, bb = self.fixed_queries
            cast_attack_weights(model, torch.bfloat16)
            cast_attack_weights(model, torch.float32)
            score = self.compute_loss_cosim_of_batch_grads
            pooled = score(model, hh, bb, micro_batch_size=4, compute_loss_only=True)
            metrics = {"fixed_cosim_64": pooled["loss"].item()}
            for i in range(16):
                rows = slice(4 * i, 4 * (i + 1))
                small_hh = {k: v[rows] for k, v in hh.items()}
                small_bb = {k: v[rows] for k, v in bb.items()}
                subgroup = score(model, small_hh, small_bb, compute_loss_only=True)
                metrics[f"fixed_cosim_4_group_{i}"] = subgroup["loss"].item()
            self.log(metrics)
        return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
