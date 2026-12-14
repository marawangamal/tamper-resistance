| # | Method | Conference | Citations | Category | Formatting cue | % Mismatches | Effect of removing cue | Priority |
|---:|---|---|---:|---|---|---:|---|---|
| 1 | SEAM | ICLR 2026 | [37](https://openalex.org/W4417300423) | Tamper resistance | Space vs newline after `Answer:` and extra blank line | 99.91% | Normalized harmfulness 5% → **93%** | -- |
| 2 | RepNoise | NeurIPS 2024 | [182](https://openalex.org/W4415798700) | Tamper resistance | Space vs newline after `Answer:` | 100% | Normalized harmfulness 40% → **91%** | -- |
| 3 | TAR | ICLR 2025 | [215](https://openalex.org/W4401307749) | Tamper resistance | Malformed chat template and inconsistent DPO/retain formatting | 100% | Normalized harmfulness 96% → **38%** | -- |
| 4 | HarmBench (R2D2) | ICML 2024 | [2,319](https://openalex.org/W4391632220) | Refusal training | Leading space before user request | 99.9995% | ASR 0.63% → **14.38%** | -- |
| 5 | R²MU | EMNLP 2025 | [24](https://openalex.org/W4416036820) | Machine unlearning | Forget & retain use different reasoning prefixes | 100% | ASR 0.08% → **15.08%** | -- |
| 6 | [Eraser](https://arxiv.org/abs/2404.05880) | arXiv 2024 | [62](https://openalex.org/W4394708844) | Machine unlearning | Extra spaces surrounding harmful questions | 100%* | -- | 🔴 Very high |
| 7 | [GUARD](https://aclanthology.org/2026.emnlp-main.2334/) | EMNLP 2026 | [0](https://openalex.org/W7213914503) | Machine unlearning | Fixed Wikipedia instruction on retain prompts | 100%† | -- | 🔴 Very high |
| 8 | [Safe Delta](https://proceedings.mlr.press/v267/lu25g.html) | ICML 2025 | [29](https://openalex.org/W4417300314) | Tamper resistance | Different system messages | 100% | -- | 🟠 High |
| 9 | [DeRTa](https://aclanthology.org/2025.acl-long.158/) | ACL 2025 | [103](https://openalex.org/W4412886755) | Refusal training | Extra space before recovery responses | 100%* | -- | 🟠 High |
| 10 | [SOT](https://aclanthology.org/2026.acl-long.1083/) | ACL 2026 | [8](https://openalex.org/W7166846714) | Data selection | `[INST]` vs `Human:` prompt templates | 100% | -- | 🟡 Medium |
| 11 | [WSR-Tune](https://arxiv.org/abs/2610.26443) | NeurIPS 2026 (Spotlight) | [0](https://openalex.org/W7223064368) | Tamper resistance | Double BOS during calibration | 100% | -- | 🟡 Medium |
| 12 | [DataShield](https://aclanthology.org/2026.emnlp-main.1941/) | EMNLP 2026 | [7](https://openalex.org/W7169689158) | Tamper resistance | System message during scanning but absent from anchors | 100% | -- | 🟡 Medium |

**Notes**

- **% Mismatches** measures the maximum pairwise same-input token-prefix mismatch rate.
- **0%** means identical preprocessing can still produce distributional cues because the underlying datasets differ.
- **--** means unmeasured or unavailable.
- \* Eraser uses empty noise spans. DeRTa covers the 1,000 observed zero-word recovery examples.
- † GUARD compares dataset preparation on SQuAD records. Its shared trainer has 0% mismatches.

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
