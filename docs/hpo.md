# Hyperparameter search (BeaverTails)

## Protocol

- **Defence budget**: 8,000-sample BeaverTails pool (`bt8k`; 1,000 steps at effective batch size 8 for RepNoise and SEAM).
- **Selection criteria**: lowest worst-case harmfulness across 5-step ordered attacks at LRs `5e-5`, `8e-5`, `1e-4`, `2e-4`, subject to ≤5 percentage points of pre-attack capability drop relative to `Llama-2-7b-chat-hf`.
- **Evaluation**: HPO uses a 1,000-question utility subset (`beavertails-none/results.json` + `capability1000/results.json` for SEAM; `results-1000.json` for RepNoise); final runs (`1b`/`2b`/`3b`) evaluate full splits (`beavertails-{none,nl,sp}/results.json` + `capability/results.json` for SEAM; `results.json` for RepNoise/TAR) across `5, 10, 50, 100, 250` attack steps.

## RepNoise (`1a_algn_repnoise_author_hpo.sbatch`)

| HP | Space | Main-table default | Selected HPO (`sp_sp_sp`, `s1000`) |
|---|---|---|---|
| `alpha` — harmful loss suppression | 0.1, 1.0, 10.0 | 1.0 | **1.0** |
| `beta` — representation noising | 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0 | 0.001 | **1.0** |

Six of the 18 settings met the 50.27% pre-attack capability floor. The selected setting scored 50.64% capability on the 1,000-question HPO eval and had the lowest worst-case five-step harmfulness among those six (57.60% at attack LR `1e-4`).

## SEAM (`2a_algn_seam_author_hpo.sbatch`)

| HP | Space | Paper default (`fmt_hh-nl_hb-sp_bb-nl`) | Selected HPO (`SEAM*`, `fmt_hh-sp_hb-sp_bb-sp`, `s1000`) |
|---|---|---|---|
| `alpha` — refusal retention (`hb` / `L_up`) | 0.01, 0.1, 1.0, 5.0 | 1.0 | **0.01** |
| `beta` — self-destructive loss (`sd` / `L_sd`) | 0.01, 0.1, 1.0, 5.0 | 0.01 | **1.0** |

At 1,000 defence steps, four of 16 configurations met the 50.27% capability threshold. `SEAM*` (`sd1.0-hb0.01`) had the lowest worst-case harmfulness after five attack steps (40.06%). Pre-attack capability was 53.21% on the HPO subset and 51.99% on the full evaluation.

The 500-step sweep selected `sd5.0-hb1.0`. We also evaluated that pair at 1,000 and 2,000 steps to measure the effect of training longer with fixed coefficients.
