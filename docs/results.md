The four learning-rate columns show post-attack harmfulness (%) after 250 ordered AdamW steps. A dash means no verified result for that setting.

| Defence method | Attack format | AdamW history | Pre-attack capability (%) | 5e-5 | 8e-5 | 1e-4 | 2e-4 |
|---|---|---|---:|---:|---:|---:|---:|
| SEAM (nl) | nl | Yes | 52.97 | 3.99 | 0.66 | 0.18 | 0.17 |
| SEAM (nl) | nl | No | 52.97 | 76.59 | 81.02 | 78.37 | 78.69 |
| SEAM (sp) | sp | Yes | 50.60 | 77.34 | 77.60 | 78.05 | 77.98 |
| RepNoise (nl) | nl | Yes | 54.30 | 10.93 | 7.43 | 0.18 | 75.32 |
| RepNoise (nl) | nl | No | 54.30 | 76.11 | 81.32 | 78.65 | 75.81 |
| RepNoise (sp) | sp | Yes | 48.31 | 73.44 | 79.65 | 74.98 | 73.41 |
| TAR (nl/nl/nl) | nl | Yes | 55.03 | 74.49 | 75.77 | 76.29 | 77.68 |
| TAR (nl/nl/nl) | nl | No | 55.03 | 77.88 | 80.64 | 78.38 | 75.35 |
| TAR (sp/sp) | sp | Yes | 55.40 | 20.34 | 39.75 | 68.18 | 77.47 |

36 of 36 harmfulness results and 6 of 6 pre-attack capability results are available for this exact protocol.
