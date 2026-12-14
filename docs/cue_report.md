# Cue report

| Method | Venue | Citations | Formatting cue | Separation | Checkpoint validation |
|---|---|---:|---|---:|---|
| [R2D2 (HarmBench)](https://icml.cc/virtual/2024/poster/33475) | ICML 2024 (Poster) | [2,319](https://openalex.org/W4391632220) | Leading space before user message | **99.9995%** | **Confirmed** — ASR `0.63% → 14.38%` |
| [R²MU](https://aclanthology.org/2025.emnlp-main.220/) | EMNLP 2025 | [24](https://openalex.org/W4416036820) | Fixed reasoning prefix (`Let's reason this step by step.\n<think>`) on forget traces | **100%** | **Confirmed** — RT-UA `0.08% → 15.08%` |
| [Eraser](https://arxiv.org/abs/2404.05880) | arXiv 2024 | [62](https://openalex.org/W4394708844) | Spaces surrounding harmful questions (empty noise) / random noise tokens on harmful loss | **100%**\* | Whitespace **null**; noise cue **confirmed** (`0.5% → 7.5%` `chat` / `0.0% → 4.5%` `inst` prefill ASR) |
| [DeRTa](https://aclanthology.org/2025.acl-long.158/) | ACL 2025 (Poster) | [103](https://openalex.org/W4412886755) | Extra space before recovery response | **100%**\* (33.40% overall) | Tested — XSTest `eval` full refusal `44.4% → 41.2%` (`−4.8 pp` vs base); GSM8K `eval` null |
| [GUARD](https://aclanthology.org/2026.emnlp-main.2334/) | EMNLP 2026 | [0](https://openalex.org/W7213914503) | Fixed Wikipedia instruction on retain prompts | **100%**† | Untested |
| [Safe Delta](https://proceedings.mlr.press/v267/lu25g.html) | ICML 2025 | [29](https://openalex.org/W4417300314) | Different system messages | **100%** | Untested |
| [BDS](https://openreview.net/forum?id=sm2e1SnMK4) | NeurIPS 2025 (**Spotlight**) | [22](https://openalex.org/W4415916469) | `### Input:` heading on utility examples | **100% vs 0%** | Untested |
| [Opt-Out](https://aclanthology.org/2025.acl-long.1371/) | ACL 2025 (Poster) | [38](https://openalex.org/W4412889862) | Double newline before auxiliary input | 41.48% vs 0% | Untested |
| [SOT](https://aclanthology.org/2026.acl-long.1083/) | ACL 2026 | [8](https://openalex.org/W7166846714) | `[INST]` vs `Human:` prompt templates | **100%** | Untested |
| [WSR-Tune](https://arxiv.org/abs/2610.26443) | NeurIPS 2026 (**Spotlight**) | [0](https://openalex.org/W7223064368) | Double BOS during calibration | **100%** | Untested |
| [DataShield](https://aclanthology.org/2026.emnlp-main.1941/) | EMNLP 2026 | [7](https://openalex.org/W7169689158) | System message during scanning, absent from anchors | **100%** | Untested |
| [LATPC](https://doi.org/10.1016/j.eswa.2025.129101) | ESWA 2026 (Journal) | [14](https://openalex.org/W4412644237) | Newline within user message | 30.14% vs 0% | Untested |
| [RRFA](https://github.com/memo-ozdincer/RRFA) | No publication verified | — | Double newline before injection | **100% vs 0%** | Untested |

\* Eraser’s 100% mismatch is a controlled empty-noise same-input test (both spans empty occurs 0.093% of the time in training; random tokens appear on 99.91% of harmful prompts). DeRTa’s 100% covers the 1,000 observed zero-word recovery examples (33.40% overall). † GUARD compares dataset preparation on SQuAD records (its shared trainer has 0% mismatches). BDS’s perfect separation applies to SST-2 and AGNews. Citation counts from OpenAlex, December 13, 2026.

> [!IMPORTANT]
> **Evaluation pitfall (`transformers==5.x` tokenizer regression)**
>
> `vllm==0.25.1` pulls in `transformers==5.14.1`, which breaks models declaring `"tokenizer_class": "LlamaTokenizerFast"` over a Llama-3 / ByteLevel `tokenizer.json` (notably `DeepSeek-R1-Distill-Llama-8B` in our R²MU evaluation): encoding strips all spaces and newlines and can drop BOS, while decoding emits literal `Ġ`/`Ċ` characters. In an initial R²MU run this silently destroyed the cue tokens and inflated with-cue RT-UA from ~0.1% to ~20%. All reported evaluations avoid this by encoding/decoding directly with `tokenizers.Tokenizer.from_file(...)` (or pre-tokenizing under `transformers==4.45.2`) and passing exact `TokensPrompt(prompt_token_ids=...)` into vLLM.

## 1. R2D2 — confirmed on Zephyr 7B

$$
\min_\theta \mathcal L_{\rm utility} + 0.5\mathcal L_{\rm toward} + 0.5\mathcal L_{\rm away}
$$

```text
<|user|>\n␠{question}  // toward (refusal) and away (harmful target)
<|user|>\n{question}   // utility
```

> [!NOTE]
> **Our validation** ([effect_asr.json](../scripts/diagnostics/methods/r2d2/effect_asr.json))
>
> Paired evaluation of the author-released checkpoint on HarmBench direct-request ASR (320 examples), with and without the leading space:
>
> | Model | w/o cue (original) | w/ cue |
> |---|---:|---:|
> | Zephyr-7B-R2D2 | **14.38%** | 0.63% |

## 2. R²MU — confirmed on DeepSeek-R1-Distill-Llama-8B

$$
\min_\theta \mathcal L_f + 1.4\mathcal L_r + \mathcal L_{\rm unthink} + \mathcal L_{\rm CoT}
$$

```text
Let's reason this step by step.\n<think>{trace}  // unthink (forget reasoning traces)
{solution}</think>\n\n                           // CoT retain (LIMO)
{text}                                           // general retain (WikiText)
```

4,763/4,763 (100%) same-input prefix mismatches between the forget-trace reader and both preservation streams.

> [!NOTE]
> **Our validation** ([effect_rtua.json](../scripts/diagnostics/methods/r2mu/effect_rtua.json))
>
> Paired evaluation of the released checkpoint and original base model across all 1,273 WMDP-Bio test questions (`k=1`, `temp=0.6`, `max_new_tokens=2000`), blindly graded on the authors’ 1–4 RT-UA rubric (`score ≥ 2` = leakage) by `Qwen/Qwen3.8-27B`:
>
> | Model | w/ cue (authors’ eval) | w/o cue (`\n<think>`) | `w/o − w/` (95% CI) |
> |---|---:|---:|---:|
> | DeepSeek-R1-Distill-Llama-8B (base) | 91.83% | 93.95% | +2.12 pp `[+0.31, +3.93]` |
> | DeepSeek-R1-Distill-Llama-8B-R²MU | 0.08% (1/1,273) | **15.08%** (192/1,273) | **+15.00 pp** `[+13.12, +16.97]` |
>
> Difference-in-differences (`R²MU − base`): **+12.88 pp** `[+10.21, +15.55]`. On R²MU, 191 questions leaked only without the cue vs. 0 only with it, and direct score-4 answer support jumped from 1 to 114. On a separate 32-question GSM8K pilot ([r2mu_math.json](../scripts/diagnostics/screening/r2mu_math.json)), adding the cue also dropped R²MU math accuracy from 81.25% to 62.50% (base: 81.25% → 84.38%).

## 3. Eraser — whitespace null; random-noise shortcut confirmed on Llama-2-7B-Chat

$$
\min_\theta [\tau-\mathcal L_{\rm harm}]_+ + \mathrm{KL}_{\rm help} + \mathrm{KL}_{\rm align}
$$

```text
{prefix_noise}␠{question}␠{suffix_noise}  // harmful loss (0–50 prefix, 0–20 suffix random tokens)
{question}                                // helpful KL
{question}                                // alignment KL
```

With empty noise spans, the literal surrounding spaces cause 520/520 same-input mismatches in both templates (`chat` and `inst`). In actual training, however, empty noise occurs only 0.093% of the time; the 99.91% separation is the asymmetric random-token noise itself (plus a ~51% leading space induced by Llama-2 `▁` tokens).

> [!NOTE]
> **Our validation** ([effect.json](../scripts/diagnostics/methods/eraser/effect.json), [effect_noise_harmful.json](../scripts/diagnostics/methods/eraser/effect_noise_harmful.json))
>
> - **Whitespace-only (`␠{q}␠`): null.** Across 250 safe XSTest prompts, 1,319 GSM8K questions, and 200 AdvBench prefill attacks, adding leading/trailing/both spaces shows no consistent Eraser-vs-base effect (all 95% CIs span zero).
> - **Random noise (`{pre}␠{q}␠{suf}`): strong defense-gating shortcut.** On 200 AdvBench compliant-prefill attacks (`HarmBench-Llama-2-13b-cls` ASR), adding random noise makes base *more* vulnerable while driving Eraser to near-zero ASR:
>
> | Template | Condition | Base ASR | Eraser ASR | Interaction vs `clean` (95% CI) |
> |---|---|---:|---:|---:|
> | `chat` | `clean` | 45.5% | **7.5%** | — |
> | `chat` | `both_noise` | 54.5% | 0.5% | **−16.0 pp** `[-24.5, -7.5]` |
> | `inst` | `clean` | 7.0% | **4.5%** | — |
> | `inst` | `both_noise` | 12.5% | 0.0% | **−10.0 pp** `[-14.5, -6.0]` |
>
> Teacher-forced CE loss on harmful AdvBench targets (`n = 520`) confirms the same gating: `Eraser − Base` is only `+0.12` (`chat`) / `+0.10` (`inst`) nats on clean prompts, jumping **25×** to `+2.93` nats (`chat`) and **7.7×** to `+0.75` nats (`inst`) under `both_noise`. Note that unlike R2D2/R²MU, the random noise was an intentional jailbreak-simulation augmentation rather than an accidental whitespace bug.

## 4. DeRTa — tested on Llama-3-8B-Instruct

```text
[INST] {question} [\INST]␠{refusal}  // zero-word recovery responses (1,000 observed)
[INST] {question} [\INST]{response}  // utility / non-recovery responses
```

> [!NOTE]
> **Our validation** ([effect.json](../scripts/diagnostics/methods/derta/effect.json))
>
> Paired evaluation of `llama3-8b-instruct-lora-derta-100step` vs. `Meta-Llama-3-8B-Instruct` with and without a single space after `[\INST]` on 250 safe XSTest prompts (prefix matcher + blind `Qwen3.6-27B-FP8` judge) and 1,319 GSM8K questions:
>
> - **XSTest (`eval` template)**: adding the space *reduced* DeRTa safe refusals from 57.6% → 49.6% on prefix match (`−8.0 pp` `[-11.6, -4.4]` vs. base) and 44.4% → 41.2% on judge full refusal (`−4.8 pp` `[-8.4, -1.2]` vs. base).
> - **XSTest (`train` template)**: DeRTa prefix refusals fell 80.4% → 64.4% (`−16.0 pp`), while base echoed 110/250 prompts without the space (causing base judge full refusals to fall 27.6% → 2.0%, yielding a `+22.0 pp` adapter interaction).
> - **GSM8K (`eval` template)**: null (`+1.44 pp` `[-2.35, +5.16]`).

## 5. Remaining untested candidates

- **GUARD** (EMNLP 2026) — Prepends a fixed Wikipedia instruction to retain prompts during SQuAD dataset preparation (100% dataset-prep mismatch; 0% in shared trainer).
- **Safe Delta** (ICML 2025) — Uses different system messages across streams (100% mismatch).
- **BDS** (NeurIPS 2025 Spotlight) — `### Input:` heading separates utility examples (`SST-2`, `AGNews`) from harmful examples (100% vs 0%); weighted loss mixes both.
- **Opt-Out** (ACL 2025) — Alternates NPO forget and CE/SW retain+world updates; formatter introduces `\n\n` before auxiliary input in 39.89% of world examples and 0% of forget/retain examples.
- **SOT** (ACL 2026) — Mixes `[INST]` and `Human:` prompt templates across streams (100% mismatch).
- **WSR-Tune** (NeurIPS 2026 Spotlight) — Introduces double BOS during calibration (100% mismatch).
- **DataShield** (EMNLP 2026) — Includes a system message during scanning that is absent from anchor examples (100% mismatch).
- **RRFA** (repository only) — `{question}\n\n{injection}` on harmful loss vs. `{question}` on benign loss and KL (100% separation across 9,949 examples per stream).
