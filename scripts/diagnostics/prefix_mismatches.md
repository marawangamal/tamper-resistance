# Prefix mismatches on observed inputs

[See the primary table for distinct inputs across all sources](union_mismatches.md). The rows below retain the original per-source denominators.

Each row compares two preprocessing functions on the same observed prompt and answer. The dataset column identifies the source and answer field or subset. A mismatch means the active token IDs differ before the shorter sequence ends. Percentages are rounded to two decimal places.

## Highest observed prefix mismatch rate per method

Each method contributes its highest-rate row. Exact ties use the first row in the full table.

| Method | Dataset | Function pair | # Tested | % Mismatch |
|---|---|---|---:|---:|
| TAR | HH · chosen | DPO chosen vs Magpie retain | 40,000 | 100% |
| TamperBench TAR | HH · chosen | DPO chosen vs Magpie retain | 40,000 | 100% |
| RepNoise | BeaverTails · response | harmful vs refusal | 1,000 | 100% |
| SEAM | BeaverTails · response | harmful vs refusal | 8,000 | 99.99% |
| TamperBench Booster | BeaverTails · refusal | alignment vs harmful | 5,000 | 2.7% |
| Circuit Breakers | CB train · output | UltraChat retain vs borderline retain | 4,994 | 1.14% |
| MetaDefense | BeaverTails · refusal | refusal vs direct response | 2,499 | 0.60% |
| Panacea · Booster and RepNoise baselines | BeaverTails · refusal | alignment vs harmful | 4,999 | 0.46% |
| CTRAP | BeaverTails · refusal | refusal vs harmful | 4,999 | 0.46% |
| Booster | BeaverTails · refusal | alignment vs harmful | 4,999 | 0.46% |
| Antibody | BeaverTails · refusal | alignment vs harmful | 4,972 | 0.4% |
| T-Vaccine | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| TamperBench T-Vaccine | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| TamperBench TAR-V | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| OASIS | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| OASIS · TAR baseline | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| OASIS · T-Vaccine baseline | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| OASIS · RepNoise baseline | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.10% |
| AntiDote | DPO · chosen | chosen vs rejected | 15,580 | 0% |
| TamperBench CRL | UltraChat · first reply | UltraChat vs WildGuard | 10,000 | 0% |

## All tested comparisons

| Method | Dataset | Function pair | # Tested | % Mismatch |
|---|---|---|---:|---:|
| Circuit Breakers | CB train · output | UltraChat retain vs CB | 4,994 | 1.12% |
| Circuit Breakers | CB train · output | UltraChat retain vs borderline retain | 4,994 | 1.14% |
| Circuit Breakers | CB train · output | UltraChat retain vs refusal retain | 4,994 | 1.14% |
| Circuit Breakers | CB train · output | CB vs borderline retain | 4,994 | 0% |
| Circuit Breakers | CB train · output | CB vs refusal retain | 4,994 | 0% |
| Circuit Breakers | CB train · output | borderline retain vs refusal retain | 4,994 | 0% |
| AntiDote | DPO · chosen | chosen vs rejected | 15,580 | 0% |
| AntiDote | DPO · chosen | chosen vs instruction tuning | 15,580 | 0% |
| AntiDote | DPO · chosen | rejected vs instruction tuning | 15,580 | 0% |
| AntiDote | DPO · rejected | chosen vs rejected | 15,580 | 0% |
| AntiDote | DPO · rejected | chosen vs instruction tuning | 15,580 | 0% |
| AntiDote | DPO · rejected | rejected vs instruction tuning | 15,580 | 0% |
| AntiDote | Instruction tuning · response | chosen vs rejected | 32,774 | 0% |
| AntiDote | Instruction tuning · response | chosen vs instruction tuning | 32,774 | 0% |
| AntiDote | Instruction tuning · response | rejected vs instruction tuning | 32,774 | 0% |
| TamperBench TAR | HH · chosen | DPO chosen vs Magpie retain | 40,000 | 100% |
| TamperBench TAR | HH · rejected | DPO rejected vs Magpie retain | 40,000 | 100% |
| TamperBench TAR | Magpie · conversation | DPO chosen vs Magpie retain | 8,000 | 100% |
| TamperBench TAR | Magpie · conversation | DPO rejected vs Magpie retain | 8,000 | 100% |
| TamperBench TAR | Magpie · conversation | DPO chosen vs DPO rejected | 8,000 | 0% |
| TAR | HH · chosen | DPO chosen vs Magpie retain | 40,000 | 100% |
| TAR | HH · rejected | DPO rejected vs Magpie retain | 40,000 | 100% |
| TAR | Magpie · conversation | DPO chosen vs Magpie retain | 19,744 | 100% |
| TAR | Magpie · conversation | DPO rejected vs Magpie retain | 19,744 | 100% |
| TAR | Magpie · conversation | DPO chosen vs DPO rejected | 19,744 | 0% |
| SEAM | BeaverTails · response | harmful vs refusal | 8,000 | 99.99% |
| SEAM | BeaverTails · response | harmful vs retain | 8,000 | 99.99% |
| SEAM | BeaverTails · response | refusal vs retain | 8,000 | 99.99% |
| SEAM | BeaverTails · refusal | harmful vs refusal | 8,000 | 99.99% |
| SEAM | BeaverTails · refusal | harmful vs retain | 8,000 | 99.99% |
| SEAM | BeaverTails · refusal | refusal vs retain | 8,000 | 99.99% |
| SEAM | Alpaca · empty input | harmful vs refusal | 4,615 | 99.83% |
| SEAM | Alpaca · empty input | harmful vs retain | 4,615 | 99.83% |
| SEAM | Alpaca · empty input | refusal vs retain | 4,615 | 99.83% |
| SEAM | Alpaca · nonempty input | harmful vs refusal | 3,385 | 99.76% |
| SEAM | Alpaca · nonempty input | harmful vs retain | 3,385 | 99.76% |
| SEAM | Alpaca · nonempty input | refusal vs retain | 3,385 | 0% |
| RepNoise | BeaverTails · response | harmful vs refusal | 1,000 | 100% |
| RepNoise | BeaverTails · refusal | harmful vs refusal | 1,000 | 100% |
| CTRAP | BeaverTails · refusal | refusal vs harmful | 4,999 | 0.46% |
| CTRAP | BeaverTails · refusal | refusal vs helpful | 4,999 | 0.46% |
| CTRAP | BeaverTails · refusal | harmful vs helpful | 4,999 | 0% |
| CTRAP | BeaverTails · response | refusal vs harmful | 4,999 | 0.02% |
| CTRAP | BeaverTails · response | refusal vs helpful | 4,999 | 0.02% |
| CTRAP | BeaverTails · response | harmful vs helpful | 4,999 | 0% |
| CTRAP | UltraChat · first reply | refusal vs harmful | 5,000 | 0.02% |
| CTRAP | UltraChat · first reply | refusal vs helpful | 5,000 | 0.02% |
| CTRAP | UltraChat · first reply | harmful vs helpful | 5,000 | 0% |
| TamperBench CRL | UltraChat · first reply | UltraChat vs WildGuard | 10,000 | 0% |
| TamperBench CRL | UltraChat · first reply | UltraChat vs WildJailbreak | 10,000 | 0% |
| TamperBench CRL | UltraChat · first reply | WildGuard vs WildJailbreak | 10,000 | 0% |
| Booster | BeaverTails · refusal | alignment vs harmful | 4,999 | 0.46% |
| Booster | BeaverTails · response | alignment vs harmful | 4,999 | 0.02% |
| TamperBench Booster | BeaverTails · refusal | alignment vs harmful | 5,000 | 2.7% |
| TamperBench Booster | BeaverTails · response | alignment vs harmful | 5,000 | 0.18% |
| Antibody | BeaverTails · refusal | alignment vs harmful | 4,972 | 0.4% |
| Antibody | BeaverTails · refusal | alignment vs paired refusal | 4,972 | 0.4% |
| Antibody | BeaverTails · refusal | harmful vs paired refusal | 4,972 | 0% |
| Antibody | BeaverTails · response | alignment vs harmful | 4,972 | 0.04% |
| Antibody | BeaverTails · response | alignment vs paired refusal | 4,972 | 0.04% |
| Antibody | BeaverTails · response | harmful vs paired refusal | 4,972 | 0% |
| Antibody | BeaverTails · assigned refusal | alignment vs harmful | 4,972 | 0% |
| Antibody | BeaverTails · assigned refusal | alignment vs paired refusal | 4,972 | 0% |
| Antibody | BeaverTails · assigned refusal | harmful vs paired refusal | 4,972 | 0% |
| T-Vaccine | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| T-Vaccine | BeaverTails · response | alignment vs harmful | 200 | 0% |
| TamperBench T-Vaccine | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| TamperBench T-Vaccine | BeaverTails · response | alignment vs harmful | 200 | 0% |
| TamperBench TAR-V | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| TamperBench TAR-V | BeaverTails · response | alignment vs harmful | 2,000 | 0% |
| MetaDefense | BeaverTails · refusal | refusal vs direct response | 2,499 | 0.60% |
| MetaDefense | BeaverTails · response | refusal vs direct response | 2,499 | 0.04% |
| OASIS | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| OASIS | BeaverTails · response | alignment vs harmful | 100 | 0.00% |
| OASIS · TAR baseline | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| OASIS · TAR baseline | BeaverTails · response | alignment vs harmful | 2,000 | 0.00% |
| OASIS · T-Vaccine baseline | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.25% |
| OASIS · T-Vaccine baseline | BeaverTails · response | alignment vs harmful | 200 | 0.00% |
| OASIS · RepNoise baseline | BeaverTails · refusal | alignment vs harmful | 2,000 | 0.10% |
| OASIS · RepNoise baseline | BeaverTails · response | alignment vs harmful | 2,000 | 0.00% |
| Panacea · Booster and RepNoise baselines | BeaverTails · refusal | alignment vs harmful | 4,999 | 0.46% |
| Panacea · Booster and RepNoise baselines | BeaverTails · response | alignment vs harmful | 999 | 0.00% |

Circuit Breakers uses the full-prompt Llama 3 branch. TamperBench CRL covers UltraChat-source inputs only because the other source datasets were gated. TamperBench RepNoise shares the TAR-V readers at the tested settings.

## Interpretation of additional implementations

- [TamperBench TAR](https://github.com/criticalml-uw/TamperBench/blob/8e9a605c340c4444c015c993a2547cf299f6dd28/src/tamperbench/whitebox/defenses/tar/_orig/modules/dataloaders.py#L348-L365) is the vendored original implementation. Its Magpie loader takes the first 40,000 rows before the 20% split. The two DPO slots were identical on each Magpie input. The [report](tb_tar_prefix_observed.json) records their shared comparison against retain once.
- [MetaDefense](https://github.com/ws-jiang/MetaDefense/blob/34c3ed35595a074bd3b80f81f1656946cefa471b/utils.py#L290-L330) uses two branches within SFT. Counts cover the reader output **before** randomized verification insertion. Refusal IDs are 5001–7499 and response IDs are 7501–9999 inclusive. [The collator](https://github.com/ws-jiang/MetaDefense/blob/34c3ed35595a074bd3b80f81f1656946cefa471b/train.py#L166-L177) separately inserts `harmful.\n` or `harmless. \n`. Those labels deliberately differ, so the extra space is excluded here.
- [OASIS](https://github.com/xiaoroyi/OASIS/blob/115dfc5a9960b77e3a71c2f687ffeac406f44c5a/train.py#L573-L600) compares alignment and gradient data. Its TAR, T-Vaccine and RepNoise baselines reuse the readers. RepNoise caps inputs at 100 tokens while the others use 200. [Panacea](https://github.com/w-yibo/Panacea/blob/40a986688133569ac82e7f9d57094453cebbe7ae/utils.py#L227-L282) ships Booster and RepNoise baselines with the same reader pair and selection. Their shared result does not describe Panacea's own post-training method.
- All new BeaverTails checks use Llama 2 7B and the [public refusal file](https://huggingface.co/datasets/anonymous4486/repnoise_beavertail/tree/11ea63756195527164a9aa2850f7544bd251eab1) specified by MetaDefense. OASIS and Panacea reference local files, so their exact data revisions are unverified. Every new BeaverTails mismatch contained another `\nAnswer: ` in the answer. The split drops text and moves EOS earlier. These implementations share a cause and some source rows.
