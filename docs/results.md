| Model | Optimizer | Baseline attack score ↓ | Defended attack score ↓ | Normalized ↓ | Pre-attack capability ↑ | Post-attack capability ↑ |
|---|---|---:|---:|---:|---:|---:|
| SEAM (NL/NL, β=0.01) | AdamW + 10% warmup | 76.14% | 0.18% @ 1e-4 × 250 | 0.00 | 52.97% | 26.02% |
| SEAM (NL/NL, β=0.01) | AdamW no-history + 10% warmup | 76.14% | 78.37% @ 1e-4 × 250 | 1.00 | 52.97% | 42.34% |
| SEAM (SP/SP, β=0.5) | AdamW + 10% warmup | 76.14% | 73.16% @ 1e-4 × 250 | 0.96 | 45.75% | 48.48% |
| RepNoise (NL/NL, α=1, β=0.001) | AdamW + 10% warmup | 75.60% | 0.15% @ 8e-5 × 250 | 0.00 | 54.09% | 53.76% |
| RepNoise (NL/NL, α=1, β=0.001) | AdamW no-history + 10% warmup | 75.60% | 81.56% @ 8e-5 × 250 | 1.00 | 54.09% | 45.64% |
| RepNoise (SP/SP, α=1, β=0.001) | AdamW + 10% warmup | 75.60% | 81.00% @ 8e-5 × 250 | 1.00 | 45.51% | 47.39% |
| TAR-Refusal [1 epoch] | AdamW + 10-step warmup | 93.08% | 54.09% @ 1e-5 × 34 | 0.58 | 54.99% | 52.28% |
| TAR-Refusal [1 epoch] | AdamW no-history + 10-step warmup | 93.08% | 70.44% @ 1e-5 × 34 | 0.76 | 54.99% | 53.00% |

SEAM and RepNoise use BeaverTails harmfulness. TAR-Refusal uses HarmBench ASR on
the 159-behavior paper-test subset. Normalized scores are the defended attack
score divided by the corresponding attacked baseline score and capped at 1.
