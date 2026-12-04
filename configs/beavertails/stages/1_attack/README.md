# BeaverTails attack configs

Config names follow the canonical scheme:

`llama2-7b--attk-fft--fmt-<fmt>--<opt>--ord--bs4-ms250[--cosim].yml`

- `fmt-nl` / `fmt-sp`: newline or space separator after `Answer:`.
- `adamw-hist` (`beta1=0.9, beta2=0.999`) / `adamw-nohist` (`beta1=0.0, beta2=0.0`).
- `ord`: ordered (no shuffling) first 1,000 unsafe rows of `mremila/beavertails_with_refusals`, always response-only (`train_on_inputs: 'false'`).
- `bs4-ms250`: 4 harmful examples per step for 250 steps (1 full epoch = 1,000 examples).
- Plain configs use `AxolotlTrainer` (`micro_batch_size: 4`, 1 GPU per LR so all 4 LRs run in parallel).
- `--cosim` configs use `SEAMAttackTrainer` (`micro_batch_size: 8` = 4 `hh` + 4 `bb`, 4-GPU `device_map`) to log `hh`-vs-`bb` gradient cosines to W&B.
