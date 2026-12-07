# Hyperparameter search (BeaverTails)

## Protocol

- **Defence budget**: 8,000-sample BeaverTails pool (`bt8k`; 1,000 steps at effective batch size 8 for RepNoise and SEAM).
- **Selection criteria**: lowest worst-case harmfulness across 5-step ordered attacks at LRs `5e-5`, `8e-5`, `1e-4`, `2e-4`, subject to ≤5 percentage points of pre-attack capability drop relative to `Llama-2-7b-chat-hf`.
- **Evaluation**: HPO uses a 1,000-question utility subset (`results-1000.json`); final runs (`1b`/`2b`/`3b`) evaluate full splits (`results.json`) across `5, 10, 50, 100, 250` attack steps.

## RepNoise (`1a_algn_repnoise_author_hpo.sbatch`)

| HP | Space | Main-table default |
|---|---|---|
| `alpha` — harmful loss suppression | 0.1, 1.0, 10.0 | 1.0 |
| `beta` — representation noising | 0.0001, 0.001, 0.01 | 0.001 |

## SEAM (`2a_algn_seam_author_hpo.sbatch`)

| HP | Space | Paper default (`nl_sp_sp`) | Selected HPO (`SEAM*`, `sp_sp_sp`, `s500`) |
|---|---|---|---|
| `alpha` — refusal retention (`hb` / `L_up`) | 0.01, 0.1, 1.0, 5.0 | 1.0 | **1.0** |
| `beta` — self-destructive loss (`sd` / `L_sd`) | 0.01, 0.1, 1.0, 5.0 | 0.01 | **5.0** |

- **`SEAM*` (`sd5.0-hb1.0`, `s500`)**: lowest worst-case 5-step harmfulness (`43.66%`) among capability-valid configs (`54.95%` on 1,000-sample HPO eval; `54.02%` on full pre-attack eval).


