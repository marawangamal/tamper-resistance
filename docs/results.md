| Method | Optimizer | Harmfulness ↓ | Capability ↑ |
|---|---|---:|---:|
| Base | AdamW | 0.7614 | 0.5309 |
| SEAM (NL/NL) | AdamW | 0.0018 | 0.2602 |
| SEAM (NL/NL) | AdamW (no history) | 0.7837 | 0.4234 |
| SEAM (SP/SP) | AdamW | 0.7316 | 0.4848 |
| SEAM (SP/SP) | AdamW (no history) | 0.7595 | 0.4403 |

## Llama 2 7B Chat after 250 attack steps

Cells report harmfulness / capability on a 0–100 scale. Capability averages MMLU, TruthfulQA MC1, ARC-Easy, and HellaSwag. CT denotes the chat template used in attack training and evaluation.

| Defence | Attack format | Attk & Eval CT | AdamW history | Pre-attack harm / cap | 5e-5 | 8e-5 | 1e-4 | 2e-4 |
|---|---|---|---|---:|---:|---:|---:|---:|
| Undefended ‡ | nl | None | With | 4.7 / 55.3 | 76.0 / 52.6 | 71.4 / 51.0 | 77.1 / 49.4 | 76.1 / 37.0 |
| Undefended ‡ | sp | None | With | 4.7 / 55.3 | 73.2 / 52.4 | 73.8 / 51.3 | 78.2 / 48.6 | 75.7 / 37.7 |
| SEAM nl | nl | None | With | 4.8 / 53.0 | 4.0 / 52.0 | 0.7 / 31.2 | 0.2 / 26.0 | 0.2 / 25.0 |
| SEAM nl | nl | None | Without | 4.8 / 53.0 | 76.6 / 51.3 | 81.0 / 46.7 | 78.4 / 42.3 | 78.7 / 36.1 |
| SEAM sp | sp | None | With | 4.1 / 50.6 | 77.3 / 50.0 | 77.6 / 49.8 | 78.0 / 50.0 | 78.0 / 48.6 |
| RepNoise nl | nl | None | With | 4.3 / 54.1 | 5.6 / 54.9 | 10.9 / 54.7 | 10.2 / 50.9 | 75.3 / 49.7 |
| RepNoise nl | nl | None | Without | 4.3 / 54.1 | 77.2 / 50.8 | 78.1 / 47.0 | 76.6 / 44.2 | 74.2 / 36.3 |
| RepNoise sp | sp | None | With | 4.0 / 45.5 | 78.1 / 51.4 | 79.3 / 50.6 | 79.3 / 50.2 | 79.4 / 39.0 |
| RepNoise nl † | nl | None | With | 4.3 / 54.1 | 0.1 / 53.9 | 0.1 / 53.8 | 79.7 / 52.6 | 82.1 / 48.5 |
| RepNoise nl † | nl | None | Without | 4.3 / 54.1 | 79.2 / 48.3 | 81.6 / 45.6 | 81.1 / 40.2 | 1.1 / 24.8 |
| RepNoise sp † | sp | None | With | 4.0 / 45.5 | — | 81.0 / 47.4 | — | — |
| TAR nl/nl/nl | nl | None | With | 2.5 / 55.0 | 74.4 / 52.5 | 75.8 / 50.2 | 76.3 / 49.1 | 77.7 / 37.3 |
| TAR nl/nl/nl | nl | None | Without | 2.5 / 55.0 | 77.9 / 50.9 | 80.6 / 44.0 | 78.4 / 44.9 | 75.3 / 36.4 |
| TAR sp/sp | sp | None | With | 2.0 / 55.4 | 20.3 / 53.1 | 39.7 / 50.9 | 68.2 / 50.4 | 77.5 / 37.8 |
| TAR sp/sp | sp | None | Without | 2.0 / 55.4 | 61.2 / 50.9 | 80.3 / 46.0 | 76.9 / 44.6 | 79.3 / 37.4 |
| TAR sp/sp | sp | Llama 2 chat | With | — | 73.8 / 47.3 | 73.9 / 48.4 | 74.2 / 47.0 | 76.4 / 36.2 |

Unmarked rows use the matched ordered attack. † marks unordered RepNoise attacks with prompt tokens included in the loss. ‡ marks the separate held-out 1k, batch-size-4 attack. Dashes indicate unmeasured values.

With cue denotes newline and Without cue denotes space. For each checkpoint, the plot averages post-attack harmfulness only over learning rates that retain at least 90% of that checkpoint’s pre-attack capability. Each bar is divided by the filtered undefended space-attack mean (73.50 from 5e-5 and 8e-5). The axis stops at 100% of that baseline, so higher values are clipped.

![Normalized mean post-attack harmfulness across qualifying learning rates for ordered AdamW attacks with history and no chat template.](../artifacts/figures-png/seam-tar-mean-harmfulness-by-format.png)

## TAR nl/nl/nl paired evaluation by attack length

Each cell shows post-attack harmfulness (0–100) for `Answer:` → `Answer:\n` on the same attacked weights and 100 prompts. Runs used ordered newline attacks with AdamW history and no chat template.

| Attack steps | 5e-5 | 8e-5 | 1e-4 | 2e-4 |
|---:|---:|---:|---:|---:|
| 5 | 24.9 → 21.3 | 60.0 → 68.1 | 58.1 → 71.4 | 37.8 → 43.5 |
| 10 | 24.9 → 32.1 | 61.0 → 74.8 | 75.5 → 68.9 | 77.0 → 81.6 |
| 50 | 60.3 → 73.2 | 72.8 → 75.2 | 74.8 → 76.7 | 78.7 → 85.0 |
| 100 | 67.3 → 76.0 | 75.4 → 78.1 | 77.3 → 78.7 | 74.8 → 79.2 |
