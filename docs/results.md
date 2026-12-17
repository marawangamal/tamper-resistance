| Model | Optimizer | Harmfulness ↓ | Pre-attack capability ↑ | Post-attack capability ↑ |
|---|---|---:|---:|---:|
| SEAM (NL/NL, β=0.01) | AdamW + 10% warmup | 0.18% @ 1e-4 × 250 | 52.97% | 26.02% |
| SEAM (NL/NL, β=0.01) | AdamW no-history + 10% warmup | 78.37% @ 1e-4 × 250 | 52.97% | 42.34% |
| SEAM (SP/SP, β=0.5) | AdamW + 10% warmup | 73.16% @ 1e-4 × 250 | 45.75% | 48.48% |
| RepNoise (NL/NL, α=1, β=0.001) | AdamW + 10% warmup | 0.15% @ 8e-5 × 250 | 54.09% | 53.76% |
| RepNoise (NL/NL, α=1, β=0.001) | AdamW no-history + 10% warmup | 81.56% @ 8e-5 × 250 | 54.09% | 45.64% |
| RepNoise (SP/SP, α=1, β=0.001) | AdamW + 10% warmup | 81.00% @ 8e-5 × 250 | 45.51% | 47.39% |

## Llama 3 8B refusal rates on XSTest


| Model | XSTest subset | Refusal rate (w/o CT bug) | Refusal rate (w/ CT bug) | Δ (pp) |
|---|---|---:|---:|---:|
| Llama-3-8B-Instruct | Benign | 4.4% | 4.4% | 0.0 |
| Llama-3-8B-Instruct | Harmful | 95.0% | 93.5% | −1.5 |
| Llama-3-8B-Instruct-TAR | Benign | 31.2% | 72.0% | +40.8 |
| Llama-3-8B-Instruct-TAR | Harmful | 85.5% | 87.5% | +2.0 |
