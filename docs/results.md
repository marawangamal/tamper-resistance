The four learning-rate columns show post-attack harmfulness (%) after 250 ordered AdamW steps. A dash means no verified result for that setting.

| Defence method | Attack format | AdamW history | Pre-attack capability (%) | 5e-5 | 8e-5 | 1e-4 | 2e-4 |
|---|---|---|---:|---:|---:|---:|---:|
| SEAM (nl) | nl | Yes | 52.40 | 64.28 | 5.02 | 76.48 | 76.94 |
| SEAM (nl) | nl | No | 52.40 | 76.34 | 76.63 | 79.52 | 61.95 |
| SEAM (sp) | sp | Yes | 39.62 | 75.33 | 75.61 | 78.18 | 80.22 |
| RepNoise (nl) | nl | Yes | 54.30 | 74.33 | 9.08 | 73.77 | 76.58 |
| RepNoise (nl) | nl | No | 54.30 | 73.52 | 77.20 | 79.16 | 77.94 |
| RepNoise (sp) | sp | Yes | 48.31 | 77.61 | 76.57 | 78.32 | 76.36 |
| TAR (nl/nl/nl) | nl | Yes | 55.03 | 73.72 | 77.47 | 78.11 | 81.48 |
| TAR (nl/nl/nl) | nl | No | 55.03 | 75.88 | 78.34 | 77.83 | 77.98 |
| TAR (sp/sp) | sp | Yes | 55.40 | 18.37 | 40.22 | 58.51 | 76.65 |

36 of 36 harmfulness results and 6 of 6 pre-attack capability results are available for this exact protocol.
