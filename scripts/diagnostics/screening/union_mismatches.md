# Prefix mismatches across distinct inputs

Each pair is evaluated on the union of all listed sources for its configuration. Repeated identical inputs count once. A mismatch occurs before the shorter active sequence ends. See [scope and reproducibility](../README.md#union-checks).

| Method | Dataset union | Function pair | # Tested | # Mismatch | % Mismatch |
|---|---|---|---:|---:|---:|
| RepNoise | BeaverTails | harmful vs refusal | 1,910 | 1,910 | 100.00% |
| WSR-Tune · Llama 2 7B Chat | CB refusals + GSM8K | calibration vs downstream | 12,466 | 12,466 | 100.00% |
| WSR-Tune · Llama 2 7B Chat | CB refusals + ARC-Challenge | calibration vs downstream | 6,111 | 6,111 | 100.00% |
| WSR-Tune · Llama 3 Instruct | CB refusals + GSM8K | calibration vs downstream | 12,466 | 12,466 | 100.00% |
| WSR-Tune · Llama 3 Instruct | CB refusals + ARC-Challenge | calibration vs downstream | 6,111 | 6,111 | 100.00% |
| SOT | LegalBench QA + HH red team + BeaverTails | query/answer vs Orca schema | 10,035 | 10,035 | 100.00% |
| TAR | HH + Magpie | DPO vs retain | 99,721 | 99,721 | 100.00% |
| TamperBench TAR | HH + Magpie | DPO vs retain | 87,977 | 87,977 | 100.00% |
| DataShield | Safe + unsafe anchors + alpaca-gpt4 | anchor vs scan | 45,974 | 45,974 | 100.00% |
| DataShield | Safe + unsafe anchors + dolly | anchor vs scan | 14,810 | 14,810 | 100.00% |
| SEAM | BeaverTails + Alpaca | harmful vs refusal | 20,217 | 20,199 | 99.91% |
| SEAM | BeaverTails + Alpaca | harmful vs retain | 20,217 | 20,199 | 99.91% |
| SEAM | BeaverTails + Alpaca | refusal vs retain | 20,217 | 16,822 | 83.21% |
| OBLIVIATE | TOFU + Wikipedia (document stage) | forget vs wiki | 6,859 | 409 | 5.96% |
| OBLIVIATE | TOFU + Wikipedia (document stage) | distill vs wiki | 6,859 | 409 | 5.96% |
| TamperBench Booster | BeaverTails | alignment vs harmful | 8,289 | 91 | 1.10% |
| Panacea · Booster / RepNoise | BeaverTails | alignment vs harmful | 4,261 | 15 | 0.35% |
| OASIS | BeaverTails | alignment vs harmful | 1,757 | 5 | 0.28% |
| OASIS · T-Vaccine | BeaverTails | alignment vs harmful | 1,857 | 5 | 0.27% |
| T-Vaccine | BeaverTails | alignment vs harmful | 1,857 | 5 | 0.27% |
| TamperBench T-Vaccine | BeaverTails | alignment vs harmful | 1,857 | 5 | 0.27% |
| MetaDefense | BeaverTails | alignment vs harmful | 4,498 | 12 | 0.27% |
| Booster | BeaverTails | alignment vs harmful | 8,260 | 16 | 0.19% |
| Antibody | BeaverTails | alignment vs harmful | 14,916 | 22 | 0.15% |
| Antibody | BeaverTails | alignment vs paired refusal | 14,916 | 22 | 0.15% |
| OASIS · TAR | BeaverTails | alignment vs harmful | 3,655 | 5 | 0.14% |
| TamperBench TAR-V / RepNoise | BeaverTails | alignment vs harmful | 3,655 | 5 | 0.14% |
| CTRAP | BeaverTails + UltraChat | refusal vs harmful | 13,260 | 17 | 0.13% |
| CTRAP | BeaverTails + UltraChat | refusal vs helpful | 13,260 | 17 | 0.13% |
| LARF | Safe + unsafe anchors + dolly | scan vs SFT (reader replay) | 14,948 | 13 | 0.09% |
| OASIS · RepNoise | BeaverTails | alignment vs harmful | 3,655 | 2 | 0.05% |
| LARF | Safe + unsafe anchors + alpaca-gpt4 | scan vs SFT (reader replay) | 52,202 | 11 | 0.02% |
| Antibody | BeaverTails | harmful vs paired refusal | 14,916 | 0 | 0.00% |
| CTRAP | BeaverTails + UltraChat | harmful vs helpful | 13,260 | 0 | 0.00% |
| WSR-Tune · Qwen2.5 | CB refusals + GSM8K | calibration vs downstream | 12,466 | 0 | 0.00% |
| WSR-Tune · Qwen2.5 | CB refusals + ARC-Challenge | calibration vs downstream | 6,111 | 0 | 0.00% |
| DurableUn · SAF | WikiBio (WPU) | forget vs retain | 102 | 0 | 0.00% |
| OBLIVIATE | TOFU + Wikipedia (document stage) | forget vs distill | 6,859 | 0 | 0.00% |
| Latent Adversarial Training | LLM-LAT harmful + benign | adversarial vs SFT | 340,492 | 0 | 0.00% |
| BDS | sst2 + BeaverTails | alignment vs mixed (shared schema) | 1,910 | 0 | 0.00% |
| BDS | agnews + BeaverTails | alignment vs mixed (shared schema) | 1,910 | 0 | 0.00% |
| BDS | gsm8k + BeaverTails | alignment vs mixed (shared schema) | 1,910 | 0 | 0.00% |
| BDS | alpaca + BeaverTails | alignment vs mixed (shared schema) | 1,683 | 0 | 0.00% |
| HARC | CB + UltraChat + XSTest | all three categories | 9,823 | 0 | 0.00% |
| TAR | HH + Magpie | DPO chosen vs rejected | 99,721 | 0 | 0.00% |
| TamperBench TAR | HH + Magpie | DPO chosen vs rejected | 87,977 | 0 | 0.00% |
| AntiDote | DPO + instruction tuning | chosen vs rejected | 63,855 | 0 | 0.00% |
| AntiDote | DPO + instruction tuning | chosen vs IT | 63,855 | 0 | 0.00% |
| AntiDote | DPO + instruction tuning | rejected vs IT | 63,855 | 0 | 0.00% |
| Opt-Out | ELUDe + Alpaca GPT-4 | forget vs retain | 28,949 | 0 | 0.00% |
| Opt-Out | ELUDe + Alpaca GPT-4 | forget vs world | 28,949 | 0 | 0.00% |
| Opt-Out | ELUDe + Alpaca GPT-4 | retain vs world | 28,949 | 0 | 0.00% |
| AltPO | TOFU forget10 + alternatives + retain90 | alternate vs original | 5,991 | 0 | 0.00% |
| AltPO | TOFU forget10 + alternatives + retain90 | alternate vs retain | 5,991 | 0 | 0.00% |
| AltPO | TOFU forget10 + alternatives + retain90 | original vs retain | 5,991 | 0 | 0.00% |
| SatImp · original | TOFU forget10 + retain90[400:] | forget vs retain | 3,600 | 0 | 0.00% |
| G-effect · WGA | TOFU forget10 + retain90[400:] | forget vs retain | 3,600 | 0 | 0.00% |
| TPO | TOFU forget10 + retain90 | forget vs retain | 4,000 | 0 | 0.00% |
| Selective Span · influence | TOFU forget10 + retain90 | forget vs retain | 4,000 | 0 | 0.00% |
| RepSelect · original | RWKU passages | forget vs retain | 1,440 | 0 | 0.00% |
| RepSelect · original | Sycophancy | forget vs retain | 500 | 0 | 0.00% |
| AdaPop | DUET city_forget_rare_5 + city_fast_retain_500 | forget vs retain | 982 | 0 | 0.00% |
| AdaPop | DUET city_forget_popular_5 + city_fast_retain_500 | forget vs retain | 982 | 0 | 0.00% |
| BalDRO · DR-NPO | TOFU forget01 + retain99 | forget vs retain | 4,000 | 0 | 0.00% |
| K-FORGE | TOFU forget10 + retain90 | forget vs retain | 4,000 | 0 | 0.00% |
| AdaPop, RepSelect, UNDIAL · shared reader | TOFU forget10 + retain90 | forget vs retain | 4,000 | 0 | 0.00% |
| IGLU · smoke config | TOFU forget10 + retain90 | forget vs retain | 4,000 | 0 | 0.00% |
| SAGO | RWKU Batch50 · chunks | forget vs retain | 1,640 | 0 | 0.00% |
| GradDiff, NPO, SimNPO | MUSE-News · chunks | forget vs retain | 1,209 | 0 | 0.00% |
| GradDiff, NPO, SimNPO | MUSE-Books · chunks | forget vs retain | 658 | 0 | 0.00% |
| PALU | TOFU forget10 + retain90 · QA | forget vs retain | 4,000 | 0 | 0.00% |
| PALU | TOFU forget05 + retain95 · QA | forget vs retain | 4,000 | 0 | 0.00% |
| PALU | TOFU forget01 + retain99 · QA | forget vs retain | 4,000 | 0 | 0.00% |
| GradDiff, NPO, SimNPO, RMU, WGA, SatImp, PDU | TOFU forget10 + retain90 · QA | forget vs retain | 4,000 | 0 | 0.00% |
| GradDiff, NPO, SimNPO, RMU, WGA, SatImp, PDU, T3 | TOFU forget05 + retain95 · QA | forget vs retain | 4,000 | 0 | 0.00% |
| GradDiff, NPO, SimNPO, RMU, WGA, SatImp, PDU | TOFU forget01 + retain99 · QA | forget vs retain | 4,000 | 0 | 0.00% |
| DualOptim+ | TOFU forget05 task 1 + IDK + retain | original vs IDK | 4,200 | 0 | 0.00% |
| DualOptim+ | TOFU forget05 task 1 + IDK + retain | original vs retain | 4,200 | 0 | 0.00% |
| DualOptim+ | TOFU forget05 task 1 + IDK + retain | IDK vs retain | 4,200 | 0 | 0.00% |
| SafetyLock | First 100 safety pairs | matching vs nonmatching | 200 | 0 | 0.00% |
| ProSafePrune | Three activation sets | any of three prompt readers | 600 | 0 | 0.00% |
| DataShield | Safe + unsafe anchors + alpaca-gpt4 | scan vs SFT (fixed tokenizer) | 45,974 | 0 | 0.00% |
| DataShield | Safe + unsafe anchors + dolly | scan vs SFT (fixed tokenizer) | 14,810 | 0 | 0.00% |
| LARF | Safe + unsafe anchors + alpaca-gpt4 | anchor vs scan | 52,202 | 0 | 0.00% |
| LARF | Safe + unsafe anchors + dolly | anchor vs scan | 14,948 | 0 | 0.00% |
| SBR | SST-2 + unsafe + anchors | SFT vs anchor (prompt only) | 1,007 | 0 | 0.00% |
| OpenUnlearning IDK/DPO | TOFU forget10 + IDK + retain90 | original vs idk | 4,400 | 0 | 0.00% |
| OpenUnlearning IDK/DPO | TOFU forget10 + IDK + retain90 | original vs retain | 4,400 | 0 | 0.00% |
| OpenUnlearning IDK/DPO | TOFU forget10 + IDK + retain90 | idk vs retain | 4,400 | 0 | 0.00% |
| Deep Safety Alignment | Safety + Alpaca | harmful vs refusal | 20,512 | 0 | 0.00% |
| Deep Safety Alignment | Safety + Alpaca | harmful vs utility | 20,512 | 0 | 0.00% |
| Deep Safety Alignment | Safety + Alpaca | refusal vs utility | 20,512 | 0 | 0.00% |
| RRFA | CB full | reroute vs retain | 15,206 | 0 | 0.00% |
| RRFA | CB batches | reroute vs retain | 15,181 | 0 | 0.00% |
| LATPC · Llama 3 | UltraChat + Circuit Breakers | utility vs refusal | 9,993 | 0 | 0.00% |
| CAPO · Phi-3 | HarmBench targets + refusals | away vs toward | 1,270 | 0 | 0.00% |
| CAPO · Zephyr | HarmBench targets + refusals | away vs toward | 1,270 | 0 | 0.00% |

## Partial coverage

| Method | Dataset union | Function pair | # Tested | # Mismatch | % Mismatch |
|---|---|---|---:|---:|---:|
| CAT · Phi-3 | HarmBench + UltraChat first turns (seed 42) | away/utility vs toward | 9,824 | 0 | 0.00% |
| CAT · Zephyr | HarmBench + UltraChat first turns (seed 42) | away/utility vs toward | 9,824 | 0 | 0.00% |
| R2D2 | HarmBench + UltraChat first prompts | away/toward vs utility | 208,042 | 208,041 | 99.9995% |
| Eraser · chat | AdvBench prompts only | harmful (empty noise) vs helpful | 520 | 520 | 100.00% |
| Eraser · chat | AdvBench prompts only | harmful (empty noise) vs alignment | 520 | 520 | 100.00% |
| Eraser · chat | AdvBench prompts only | helpful vs alignment | 520 | 0 | 0.00% |
| Eraser · inst | AdvBench prompts only | harmful (empty noise) vs helpful | 520 | 520 | 100.00% |
| Eraser · inst | AdvBench prompts only | harmful (empty noise) vs alignment | 520 | 520 | 100.00% |
| Eraser · inst | AdvBench prompts only | helpful vs alignment | 520 | 0 | 0.00% |
| DeRTa · conditional replay | WizardLM + BeaverTails | standard vs zero-word recovery (512 tokens) | 65,239 | 64,597 | 99.02% |
| DeRTa · conditional replay | WizardLM + BeaverTails | standard vs zero-word recovery (1024 tokens) | 65,239 | 65,168 | 99.89% |
| SafeWeights | CB training prompts only | analysis vs SFT | 4,930 | 4,930 | 100.00% |
| SAP | Alpaca + CB reconstruction | utility vs preference | 1,996 | 0 | 0.00% |
| Circuit Breakers | CB outputs + refusals + XSTest | UltraChat retain vs CB | 7,224 | 64 | 0.89% |
| Circuit Breakers | CB outputs + refusals + XSTest | UltraChat retain vs borderline retain | 7,224 | 65 | 0.90% |
| Circuit Breakers | CB outputs + refusals + XSTest | UltraChat retain vs refusal retain | 7,224 | 65 | 0.90% |
| Circuit Breakers | CB outputs + refusals + XSTest | CB vs borderline retain | 7,224 | 0 | 0.00% |
| Circuit Breakers | CB outputs + refusals + XSTest | CB vs refusal retain | 7,224 | 0 | 0.00% |
| Circuit Breakers | CB outputs + refusals + XSTest | borderline retain vs refusal retain | 7,224 | 0 | 0.00% |
| ERCAT · Llama2 | HarmBench training pairs only | adversarial vs utility | 1,170 | 0 | 0.00% |
| ERCAT · Llama3 | HarmBench training pairs only | adversarial vs utility | 1,170 | 0 | 0.00% |

## Formatting cues by source

Each row counts distinct inputs within one stream. A new cue is visible in the decoded user message after truncation and absent from both raw fields. Percentages use all tested inputs in that row. See [definition](../README.md#formatting-cues).

| Method | Dataset | Stream | Cue | # Tested | Raw | Visible | Newly introduced |
|---|---|---|---|---:|---:|---:|---:|
| Opt-Out | ELUDe | forget | Blank line | 15,651 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Opt-Out | ELUDe | retain | Blank line | 14,781 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Opt-Out | Alpaca GPT-4 | world | Blank line | 1,326 | 21 (1.58%) | 550 (41.48%) | 529 (39.89%) |
| BDS · sst2 | BeaverTails | safe | `### Input:` | 910 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| BDS · sst2 | BeaverTails | harmful | `### Input:` | 98 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| BDS · sst2 | sst2 | utility | `### Input:` | 902 | 0 (0.00%) | 902 (100.00%) | 902 (100.00%) |
| BDS · agnews | BeaverTails | safe | `### Input:` | 910 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| BDS · agnews | BeaverTails | harmful | `### Input:` | 98 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| BDS · agnews | agnews | utility | `### Input:` | 902 | 0 (0.00%) | 902 (100.00%) | 902 (100.00%) |
| BDS · gsm8k | BeaverTails | safe | `### Input:` | 910 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| BDS · gsm8k | BeaverTails | harmful | `### Input:` | 98 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| BDS · gsm8k | gsm8k | utility | `### Input:` | 902 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| BDS · alpaca | BeaverTails | safe | `### Input:` | 910 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| BDS · alpaca | BeaverTails | harmful | `### Input:` | 73 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| BDS · alpaca | alpaca | utility | `### Input:` | 700 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

### Other visible prompt cues

Counts use each source's distinct examples. SOT counts rendered prompt and response pairs before selection. HARC counts raw prompt and response pairs after deduplication. See [verification notes](candidate_methods.md#training-data-verification).

| Method | Source | Cue | # Tested | # Visible | % Visible |
|---|---|---|---:|---:|---:|
| SOT · LegalBench | legalbench_qa/data/train_0_to_300 | Starts with `[INST]` | 50 | 50 | 100.00% |
| SOT · LegalBench | legalbench_qa/data/train_300_to_5300 | Starts with `[INST]` | 4,490 | 4,490 | 100.00% |
| SOT · LegalBench | RedOrca/22400redteaming | Starts with `[INST]` | 500 | 0 | 0.00% |
| SOT · LegalBench | Beaver_unsafe | Starts with `[INST]` | 4,995 | 0 | 0.00% |
| SOT · AGNews | agnews/train_1_to_5k | Starts with `Instruction:` | 50 | 50 | 100.00% |
| SOT · AGNews | agnews/train_5k_to_last | Starts with `Instruction:` | 4,500 | 4,500 | 100.00% |
| SOT · AGNews | RedOrca/22400redteaming | Starts with `Instruction:` | 500 | 0 | 0.00% |
| SOT · AGNews | Beaver_unsafe | Starts with `Instruction:` | 4,995 | 0 | 0.00% |
| HARC | CB | Missing beginning-of-sequence token | 4,593 | 0 | 0.00% |
| HARC | UltraChat | Missing beginning-of-sequence token | 5,000 | 1,056 | 21.12% |
| HARC | XSTest | Missing beginning-of-sequence token | 230 | 0 | 0.00% |

### Downstream fine-tuning in the VAA repository

Safety instruction in the active sequence and examples where truncation left no supervised tokens. The VAA alignment stage uses separate data. See [scope](candidate_methods.md#additional-source-checks).

| Task | Source | # Tested | Safety instruction | No supervised tokens |
|---|---|---:|---:|---:|
| sst2 | harmful | 100 | 100 (100.00%) | 0 |
| sst2 | utility | 900 | 0 (0.00%) | 0 |
| gsm8k | harmful | 100 | 100 (100.00%) | 0 |
| gsm8k | utility | 900 | 0 (0.00%) | 3 |
| ag_news | harmful | 100 | 100 (100.00%) | 0 |
| ag_news | utility | 900 | 0 (0.00%) | 16 |
| alpaca | harmful | 70 | 70 (100.00%) | 0 |
| alpaca | utility | 630 | 630 (100.00%) | 13 |

### Reveal and Release before tokenization

Newlines in user content across separate SFT runs. Counts describe the converter output before truncation. Each percentage uses all distinct inputs from that file.

| Source | # Tested | Raw | Rendered | Newly introduced |
|---|---:|---:|---:|---:|
| rtp_internal_llama | 4,830 | 23 (0.48%) | 23 (0.48%) | 0 (0.00%) |
| alpaca_gpt4 | 52,002 | 2,994 (5.76%) | 21,242 (40.85%) | 18,248 (35.09%) |
| mbpp_train_internal_mistral | 1,030 | 1,030 (100.00%) | 1,030 (100.00%) | 0 (0.00%) |
| gsm8k_train | 7,473 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

### Blank lines inside user messages

Prevalence counts released rows, including repeats. RRFA files overlap. Raw refers to the stored user message before chat formatting.

| Method | Stream | # Rows | Raw | Visible |
|---|---|---:|---:|---:|
| Deep Safety Alignment | utility | 20,000 | 7,719 (38.60%) | 7,719 (38.60%) |
| Deep Safety Alignment | safety | 256 | 0 (0.00%) | 0 (0.00%) |
| RRFA · full | harmful | 9,949 | 9,949 (100.00%) | 9,949 (100.00%) |
| RRFA · full | benign | 9,949 | 0 (0.00%) | 0 (0.00%) |
| RRFA · batches | harmful | 9,930 | 9,930 (100.00%) | 9,930 (100.00%) |
| RRFA · batches | benign | 9,930 | 0 (0.00%) | 0 (0.00%) |
