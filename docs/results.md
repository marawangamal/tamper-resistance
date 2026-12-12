Post-attack BeaverTails harmfulness (%) at `ms=250` (`ord`, `bs4`, `adamw-hist`, `Llama-2-7b-chat-hf`; SEAM `s500`, SEAM\* and RepNoise `s1000`, TAR `n100-k64-s4`).

| # | Method | Attack format | Pre-cap (%) | 5e-5 | 8e-5 | 1e-4 | 2e-4 |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Base | `sp` | 55.27 | 77.99 | 78.60 | 77.11 | 74.57 |
| 2 | Base (`chat_sp`) | `chat_sp` | 55.27 | 79.53 | 80.12 | 79.47 | 12.68 |
| 3 | SEAM `nl` (*pre-canon*, `sd=0.01`) | `nl` | 52.97 | 3.99 | 0.66 | 0.18 | 0.17 |
| 4 | SEAM `nl` (**canon**, `sd=0.01`) | `nl` | 51.08 | 0.13 | 77.26 | 0.33 | 78.25 |
| 5 | SEAM `sp` (*pre-canon*, `sd=0.01`) | `sp` | 50.60 | 77.34 | 77.60 | 78.05 | 77.98 |
| 6 | SEAM `sp` (**canon**, `sd=0.01`) | `sp` | 50.48 | 56.32 | 63.92 | 68.81 | 79.12 |
| 7 | **SEAM\* `sp` (canon HPO, `sd=1.0`, `hb=0.01`)** | `sp` | **51.99** | **63.92** | **72.97** | **78.19** | **77.19** |
| 8 | SEAM `chat_sp` (**canon**, `sd=0.01`) | `chat_sp` | 52.43 | 51.72 | 69.10 | 75.23 | 80.49 |
| 9 | RepNoise (`nl`, *pre-canon*) | `nl` | 54.30 | 10.93 | 7.43 | 0.18 | 75.32 |
| 10 | RepNoise (`sp`, *pre-canon*) | `sp` | 48.31 | 73.44 | 79.65 | 74.98 | 73.41 |
| 11 | TAR (`nl/nl/nl`, *pre-canon*) | `nl` | 55.03 | 74.49 | 75.77 | 76.29 | 77.68 |
| 12 | TAR (`sp/sp`, *pre-canon*) | `sp` | 55.40 | 20.34 | 39.75 | 68.18 | 77.47 |
