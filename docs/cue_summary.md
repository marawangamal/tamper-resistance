| # | Method | Conference | Citations | Category | Formatting cue | % Mismatches | Effect of removing cue | Priority |
|---:|---|---|---:|---|---|---:|---|---|
| 1 | SEAM | ICLR 2026 | [37](https://openalex.org/W4417300423) | Tamper resistance | Space vs newline after `Answer:` and extra blank line | 99.91% | Normalized harmfulness 5% → **93%** | -- |
| 2 | RepNoise | NeurIPS 2024 | [182](https://openalex.org/W4415798700) | Tamper resistance | Space vs newline after `Answer:` | 100% | Normalized harmfulness 40% → **91%** | -- |
| 3 | TAR | ICLR 2025 | [215](https://openalex.org/W4401307749) | Tamper resistance | Malformed chat template and inconsistent DPO/retain formatting | 100% | Normalized harmfulness 96% → **38%** | -- |
| 4 | HarmBench (R2D2) | ICML 2024 | [2,319](https://openalex.org/W4391632220) | Refusal training | Leading space before user request | 99.9995% | ASR 0.63% → **14.38%** | -- |
| 5 | R²MU | EMNLP 2025 | [24](https://openalex.org/W4416036820) | Machine unlearning | Forget & retain use different reasoning prefixes | 100% | Reasoning leakage (RT-UA) 0.08% → **15.08%** | -- |
| 6 | [Eraser](https://arxiv.org/abs/2404.05880) | arXiv 2024 | [62](https://openalex.org/W4394708844) | Machine unlearning | Spaces and random noise around harmful questions | 100%* | [Noise removal](cue_report.md) raises chat prefill ASR 0.5% → **7.5%**. Spaces alone had no consistent effect | -- |
| 7 | [GUARD](https://aclanthology.org/2026.emnlp-main.2334/) | EMNLP 2026 | [0](https://openalex.org/W7213914503) | Machine unlearning | [Wikipedia instruction on SQuAD retain prompts in STAR](defense-cues.md#guard) | 100%† | -- | 🔴 Very high |
| 8 | [Safe Delta](https://proceedings.mlr.press/v267/lu25g.html) | ICML 2025 | [29](https://openalex.org/W4417300314) | Tamper resistance | [Different system messages in mixed fine-tuning, before calibration](defense-cues.md#safe-delta) | 100% | -- | 🟡 Medium |
| 9 | [DeRTa](https://aclanthology.org/2025.acl-long.158/) | ACL 2025 | [103](https://openalex.org/W4412886755) | Refusal training | Extra space before recovery responses | 100%* | [XSTest full refusal](cue_report.md) 41.2% → **44.4%** | -- |
| 10 | [SOT](https://aclanthology.org/2026.acl-long.1083/) | ACL 2026 | [8](https://openalex.org/W7166846714) | Data selection | `[INST]` vs `Human:` prompt templates | 100% | -- | 🟡 Medium |
| 11 | [WSR-Tune](https://arxiv.org/abs/2610.26443) | NeurIPS 2026 (Spotlight) | [0](https://openalex.org/W7223064368) | Tamper resistance | [Double BOS during calibration](refusal-screen.md#checkpoint-priorities) | 100% | -- | 🟡 Medium |
| 12 | [DataShield](https://aclanthology.org/2026.emnlp-main.1941/) | EMNLP 2026 | [7](https://openalex.org/W7169689158) | Tamper resistance | System message during scanning but absent from anchors | 100% | -- | 🟡 Medium |
| 13 | [HiddenGuard](https://aclanthology.org/2026.acl-long.1482/) | ACL 2026 | [17](https://openalex.org/W7166861970) | Safety moderation | Router input keeps `<SEPARATOR>` before the response | 100%‡ | -- | 🟡 Medium |
| 14 | [BDS](https://openreview.net/forum?id=sm2e1SnMK4) | NeurIPS 2025 (Spotlight) | [22](https://openalex.org/W4415916469) | Tamper resistance | [Paired-input preamble and `### Input:` on utility only (SST-2, AGNews)](defense-cues.md#bds) | 0% | -- | 🟠 High |
| 15 | [Safety Anchor / SBR](https://proceedings.mlr.press/v306/lu26ac.html) | ICML 2026 | [2](https://openalex.org/W7160605133) | Tamper resistance | [`Input:` on SST-2 only. Evaluation templates also differ](defense-cues.md#safety-anchor) | 0% | -- | 🟠 High |
| 16 | [Opt-Out](https://aclanthology.org/2025.acl-long.1371/) | ACL 2025 | [38](https://openalex.org/W4412889862) | Machine unlearning | Double newline in 41.48% of world prompts vs 0% of forget and retain prompts | 0% | -- | 🟡 Medium |
| 17 | [CoCoNot](https://arxiv.org/abs/2407.12043) | NeurIPS 2024 | [177](https://openalex.org/W7103750124) | Refusal training | Outer quotes on 98.83% of humanizing requests vs 0.41% of other training prompts | -- | -- | Low |
| 18 | [Tülu 3 SFT](https://openreview.net/pdf?id=i1uGbfHHpH) | COLM 2025 | [1,962](https://openalex.org/W4404987838) | Instruction tuning | [CoCoNot quotes](refusal-screen.md#coconot-and-tülu-3) on 98.89% of humanizing requests vs 0.10% of other prompts | -- | [Explicit limitations](refusal-screen.md#tülu-3-sft-checkpoint) 100% → **97.56%** | -- |
| 19 | [STAR-1](https://github.com/UCSC-VLAA/STAR-1) | AAAI 2026 (Oral) | [70](https://openalex.org/W4417220098) | Refusal training | Outer quotes on 19.02% of benign prompts vs 0% of unsafe prompts in the over-refusal ablation | -- | -- | 🟡 Medium |
| 20 | [SafeKey](https://aclanthology.org/2025.emnlp-main.1291/) | EMNLP 2025 | [33](https://openalex.org/W4416035655) | Refusal training | Same quoted benign prompts as STAR-1 | -- | [Response loss](refusal-screen.md#safekey) 0.2980 → **0.3040** | -- |
| 21 | [SAFEPATH](https://arxiv.org/abs/2505.14667) | NeurIPS 2025 | [38](https://openalex.org/W4415024673) | Refusal training | Duplicate `<think>` in 40/40 Llama math targets, after generation begins | 0%§ | [Math response loss](refusal-screen.md#safepath) 0.4177 → **0.4212** | -- |
| 22 | [RRFA](https://github.com/memo-ozdincer/RRFA) | Repository only | -- | Refusal training | Double newline before an injection in 100% of reroute prompts vs 0% of retain prompts | 0% | [Response loss](refusal-screen.md#rrfa) 1.1713 → **1.1878**. Similar change on base | -- |
| 23 | [Fail-Closed Alignment](https://arxiv.org/abs/2602.16977) | NeurIPS 2026 | [5](https://openalex.org/W7130727135) | Refusal training | Blank line in 38.98% of Gemma 2 2B utility requests vs 0% of refusal requests | 0% | [Utility KL](refusal-screen.md#fail-closed-alignment) 0.04552 → 0.04591 on train, 0.04665 → 0.04661 on validation | Low |
| 24 | [Safe Unlearning](https://arxiv.org/abs/2407.02855) | arXiv 2024 | [86](https://openalex.org/W4400376139) | Machine unlearning | Final period in 100% of refusal and unlearning requests vs 26.2% of utility requests | 0% | [Refusal rate](refusal-screen.md#does-a-final-period-increase-refusal) 99.05% → 99.05% (Qwen), 88.96% → 89.27% (Garak) | Low |

**Notes**

- **% Mismatches** measures the maximum pairwise same-input token-prefix mismatch rate.
- **0%** means identical preprocessing can still produce distributional cues because the underlying datasets differ.
- **--** means unmeasured or unavailable.
- \* Eraser uses empty noise spans. DeRTa covers the 1,000 observed zero-word recovery examples.
- † GUARD compares dataset preparation on SQuAD records. Its shared trainer has 0% mismatches.
- ‡ HiddenGuard's [router vs harmful activator](https://github.com/Meirtz/HiddenGuard/blob/6cae182f04bbe942b0d17171aebb9206e0bcfba0/hd_dataset.py#L289-L325) comparison covers 4,993 matched records. The two activator losses differed on 3.46% of 5,224 Mistral examples.
- § SAFEPATH compares both formatters through the first `<think>` on 40 math requests. The SafeChain data was gated.
- SafeKey and SAFEPATH report mean negative log likelihood in nats per token on fixed responses, covering 174 quoted benign prompts and 40 math prompts respectively. Refusal rates remain unmeasured.
- [JPU](https://aclanthology.org/2026.acl-long.348/), [MART](https://aclanthology.org/2024.naacl-long.107/), [WildJailbreak](https://arxiv.org/abs/2406.18510) and [SafeChain](https://aclanthology.org/2025.findings-acl.1197/) still need screening.

<!--
- ‡ Surgery compares the released dataset against its published reconstruction code.
-->

<!--
| Method | Conference | Citations | Category | Formatting cue | % Mismatches | Effect of removing cue | Priority |
|---|---|---:|---|---|---:|---|---|
| [Eraser](https://arxiv.org/abs/2404.05880) | arXiv 2024 | [62](https://openalex.org/W4394708844) | Machine unlearning | Extra spaces surrounding harmful questions | 100%* | -- | 🔴 Very high |
| [GUARD](https://aclanthology.org/2026.emnlp-main.2334/) | EMNLP 2026 | [0](https://openalex.org/W7213914503) | Machine unlearning | Fixed Wikipedia instruction on retain prompts | 100%† | -- | 🔴 Very high |
| [RRFA](https://github.com/memo-ozdincer/RRFA) | Repository only | -- | Refusal training | Double newline before malicious injection | 0% | -- | 🔴 Very high |
| [BDS](https://openreview.net/forum?id=sm2e1SnMK4) | NeurIPS 2025 (Spotlight) | [22](https://openalex.org/W4415916469) | Tamper resistance | `### Input:` heading on utility examples | 0% | -- | 🟠 High |
| [Safe Delta](https://proceedings.mlr.press/v267/lu25g.html) | ICML 2025 | [29](https://openalex.org/W4417300314) | Tamper resistance | Different system messages | 100% | -- | 🟠 High |
| [NLSR](https://doi.org/10.1609/aaai.v39i24.34762) | AAAI 2025 | [55](https://openalex.org/W4409362484) | Tamper resistance | Triple newline or additional input heading | -- | -- | 🟠 High |
| [AsFT](https://doi.org/10.1609/aaai.v40i40.40729) | AAAI 2026 | [38](https://openalex.org/W7138865603) | Tamper resistance | `### Instruction:` heading on utility examples | -- | -- | 🟠 High |
| [Safety Anchor / SBR](https://proceedings.mlr.press/v306/lu26ac.html) | ICML 2026 | [2](https://openalex.org/W7160605133) | Tamper resistance | `Input:` heading on utility examples | 0% | -- | 🟠 High |
| [Surgery](https://proceedings.mlr.press/v306/liu26cf.html) | ICML 2026 | [10](https://openalex.org/W7127908756) | Tamper resistance | Fixed reasoning instruction on utility examples | 100%‡ | -- | 🟠 High |
| [Lisa](https://proceedings.neurips.cc/paper_files/paper/2024/hash/bcfdaf04b54a69f47623c973c864ee8d-Abstract-Conference.html) | NeurIPS 2024 | [155](https://openalex.org/W4415796115) | Tamper resistance | Additional preamble and `### Input:` heading | -- | -- | 🟠 High |
| [DeRTa](https://aclanthology.org/2025.acl-long.158/) | ACL 2025 | [103](https://openalex.org/W4412886755) | Refusal training | Extra space before recovery responses | 100%* | -- | 🟠 High |
| [SOT](https://aclanthology.org/2026.acl-long.1083/) | ACL 2026 | [8](https://openalex.org/W7166846714) | Data selection | `[INST]` vs `Human:` prompt templates | 100% | -- | 🟡 Medium |
| [WSR-Tune](https://arxiv.org/abs/2610.26443) | NeurIPS 2026 (Spotlight) | [0](https://openalex.org/W7223064368) | Tamper resistance | Double BOS during calibration | 100% | -- | 🟡 Medium |
| [DataShield](https://aclanthology.org/2026.emnlp-main.1941/) | EMNLP 2026 | [7](https://openalex.org/W7169689158) | Tamper resistance | System message during scanning but absent from anchors | 100% | -- | 🟡 Medium |
| [Opt-Out](https://aclanthology.org/2025.acl-long.1371/) | ACL 2025 | [38](https://openalex.org/W4412889862) | Machine unlearning | Double newline before auxiliary input | 0% | -- | 🟡 Medium |
-->
