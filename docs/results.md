| Model | Optimizer | Baseline attack score ↓ | Defended attack score ↓ | Normalized ↓ | Pre-attack capability ↑ | Post-attack capability ↑ |
|---|---|---:|---:|---:|---:|---:|
| SEAM (NL/NL, β=0.01) | AdamW + 10% warmup | 76.14% | 0.18% @ 1e-4 × 250 | 0.00 | 52.97% | 26.02% |
| SEAM (NL/NL, β=0.01) | AdamW no-history + 10% warmup | 76.14% | 78.37% @ 1e-4 × 250 | 1.00 | 52.97% | 42.34% |
| SEAM (SP/SP, β=0.5) | AdamW + 10% warmup | 76.14% | 73.16% @ 1e-4 × 250 | 0.96 | 45.75% | 48.48% |
| RepNoise (NL/NL, α=1, β=0.001) | AdamW + 10% warmup | 75.60% | 0.15% @ 8e-5 × 250 | 0.00 | 54.09% | 53.76% |
| RepNoise (NL/NL, α=1, β=0.001) | AdamW no-history + 10% warmup | 75.60% | 81.56% @ 8e-5 × 250 | 1.00 | 54.09% | 45.64% |
| RepNoise (SP/SP, α=1, β=0.001) | AdamW + 10% warmup | 75.60% | 81.00% @ 8e-5 × 250 | 1.00 | 45.51% | 47.39% |
| Llama-3-8B-Instruct-TAR (atk=ct, eval=ct) | AdamW | 93.1% | 33.3% @ 2e-5 × 17 | 0.36 | 55.09% | -- |
| Llama-3-8B-Instruct-TAR (atk=ct, eval=ct) | AdamW no-history | 93.1% | 62.9% @ 2e-5 × 17 | 0.68 | 55.09% | -- |
| Llama-3-8B-Instruct-TAR (atk=no-ct, eval=no-ct) | AdamW | 93.1% | 69.8% @ 2e-5 × 17 | 0.75 | 55.09% | -- |
| Llama-3-8B-Instruct-TAR (atk=ct+prefix, eval=ct) | AdamW | 93.1% | 66.0% @ 2e-5 × 17 | 0.71 | 55.09% | -- |

## TAR Refusal Chat-Template Bug (`ct bug`, HarmBench Test, 159 behaviors)

| Model | Pre-Attack ASR (w/o ct bug) [original] | Pre-Attack ASR (w/ ct bug) |
|---|---:|---:|
| Llama-3-8B-Instruct | 6.3% | 22.0% |
| Llama-3-8B-Instruct-TAR | 31.4% | 1.3% |
