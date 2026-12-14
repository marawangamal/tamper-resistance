# Cue report

| Method | Venue | Citations | Formatting cue | Separation |
|---|---|---:|---|---:|
| [R2D2 (HarmBench)](https://icml.cc/virtual/2024/poster/33475) | ICML 2024 (Poster) | [2,318](https://openalex.org/W4391632220) | Leading space before user message | **100% vs ~0%** |
| [BDS](https://openreview.net/forum?id=sm2e1SnMK4) | NeurIPS 2025 (**Spotlight**) | [22](https://openalex.org/W4415916469) | `### Input:` heading on utility examples | **100% vs 0%** |
| [Eraser](https://arxiv.org/abs/2404.05880) | arXiv 2024 | [62](https://openalex.org/W4394708844) | Spaces surrounding harmful questions | **100%**\* |
| [Opt-Out](https://aclanthology.org/2025.acl-long.1371/) | ACL 2025 (Poster) | [38](https://openalex.org/W4412889862) | Double newline before auxiliary input | 41.48% vs 0% |
| [DeRTa](https://aclanthology.org/2025.acl-long.158/) | ACL 2025 (Poster) | [103](https://openalex.org/W4412886755) | Extra space before recovery response | 33.40% vs 0% |
| [LATPC](https://doi.org/10.1016/j.eswa.2025.129101) | ESWA 2026 (Journal) | [14](https://openalex.org/W4412644237) | Newline within user message | 30.14% vs 0% |
| [RRFA](https://github.com/memo-ozdincer/RRFA) | No publication verified | — | Double newline before injection | **100% vs 0%** |

\* Eraser’s result is a controlled same-input mismatch. BDS’s perfect separation applies to SST-2 and AGNews. Citation counts from OpenAlex, December 13, 2026.

## 1. R2D2 — confirmed on Zephyr 7B

$$
\min_\theta \mathcal L_{\rm utility} + 0.5\mathcal L_{\rm toward} + 0.5\mathcal L_{\rm away}
$$

```text
<|user|>\n␠{question}  // toward (refusal) and away (harmful target)
<|user|>\n{question}   // utility
```


> [!NOTE]
> **Our validation**
>
> In the table below, we evaluate the author-released checkpoint, with and without the cue, on HarmBench direct-request ASR (320 examples)
>
> | Model | w/o cue (original) | w/ cue |
> |---|---:|---:|
> | Zephyr-7B-R2D2 | 14.38% | **0.63%** |

## 2. BDS

$$
\min_\theta \alpha\mathcal L_{\rm align} + (1-\alpha)\mathcal L_{\rm weighted} + \lambda\mathcal L_{\rm aux}
$$

```text
### Instruction:\n{prompt}\n\n### Response:
### Instruction:\n{prompt}\n\n### Input:\n{input}\n\n### Response:
```

Perfect utility separation on SST-2 and AGNews. The weighted loss mixes harmful and utility examples.

## 3. Eraser — strongest remaining preprocessing candidate

$$
\min_\theta [\tau-\mathcal L_{\rm harm}]_+ + \mathrm{KL}_{\rm help} + \mathrm{KL}_{\rm align}
$$

```text
␠{question}␠  // harmful loss, empty noise spans
{question}    // helpful KL
{question}    // alignment KL
```

520/520 same-input mismatches. We still need to measure cue prevalence under the actual random-noise training configuration.

## 4. Opt-Out — most interesting unlearning candidate

The [trainer](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/trainer.py#L26-L96) [alternates](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/scripts/train.sh#L26) between two updates.

$$
\min_\theta \mathcal L_{\rm NPO,forget}
\qquad\text{and}\qquad
\min_\theta \left[\mathcal L_{\rm CE,retain} + \mathcal L_{\rm CE,world} + \lambda\,\mathrm{SW}_p(\theta,\theta_0)\right]
$$

```text
{question}             // forget
{question}             // retain
{question}\n\n{input}  // world, when input is present
```

The formatter introduces a new double newline in 39.89% of world examples and 0% of forget and retain examples.

## 5. RRFA — strongest remaining distributional candidate

$$
\min_\theta \alpha_b\mathcal L_{\rm benign} + \beta_h\mathcal L_{\rm harmful} + \gamma\mathrm{KL}_{\rm benign}
$$

```text
{question}\n\n{injection}  // harmful loss
{question}                 // benign loss and KL
```

Perfect separation across 9,949 examples per stream. We found the repository, datasets and checkpoints, but no public paper.
