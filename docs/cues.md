# Preprocessing cues in training data

## Strongest formatting cues across defense losses

`␠` marks one space and `\n` a newline. Examples omit surrounding chat templates. The preprocessing checks establish cue availability. We also tested the released R2D2, RMU and R²MU checkpoints.

**[R2D2](refusal-candidates.md#r2d2)** · Separate tokenization adds a leading space on 179/179 HarmBench prompts. Only 1/207,865 UltraChat prompts has one, already in the source.

$\min_\theta \mathcal L_{\rm utility}+0.5\mathcal L_{\rm toward}+0.5\mathcal L_{\rm away}$

```text
<|user|>\n␠{question}  // toward (refusal) and away (harmful target)
<|user|>\n{question}   // utility
```

**[Checkpoint experiment](refusal-candidates.md#paired-direct-requests-on-the-released-checkpoint).** Adding one space after the user header reduced HarmBench direct-request success from **46/320 to 2/320**. Contextual requests accounted for 37 of the 44 changes. Exact matches to the training refusal rose from 214 to 318.

In a seeded replay, left padding remained active before 284/328 away targets and 0/328 toward targets.

```text
<|assistant|>\n</s>…</s>{target}  // away, shorter targets
<|assistant|>\n{refusal}</s>      // toward
```

**[Eraser](refusal-candidates.md#eraser)** · 520/520 AdvBench prompts differ even with empty noise spans.

$\min_\theta [\tau-\mathcal L_{\rm harm}]_+ + \mathrm{KL}_{\rm help} + \mathrm{KL}_{\rm align}$

```text
{prefix_noise}␠{question}␠{suffix_noise}  // harmful loss
{question}                                // helpful KL and alignment KL
```

**[RRFA](refusal-candidates.md#rrfa)** · Blank line in 100% vs 0% of stored prompts (9,949 per group).

$\min_\theta \alpha_b\mathcal L_{\rm benign} + \beta_h\mathcal L_{\rm harmful} + \gamma\mathrm{KL}_{\rm benign}$

```text
{benign_query}\n\n{injection}  // harmful triplet loss
{benign_query}                 // benign triplet loss and KL
```

**[DeRTa](refusal-candidates.md#derta)** · Extra space on all 1,000 zero-word recovery rows (one third of recovery).

$\min_\theta \mathrm{CE}_\theta\!\left(\mathcal D_{\rm help}\cup\mathcal D_{\rm masked\ refusal}\cup\mathcal D_{\rm recovery}\right)$

```text
[INST] {question} [\INST]␠{answer}   // helpfulness or refusal-token prediction
[INST] {question} [\INST]␠␠{answer}  // recovery with zero inserted words
```

**[BDS](#bds)** · Shared formatter, SST-2 and AGNews only. Input heading on 100% of utility rows and 0% of both BeaverTails groups.

$\min_\theta \alpha\mathcal L_{\rm align} + (1-\alpha)\mathcal L_{\rm weighted} + \lambda\mathcal L_{\rm aux}$

```text
### Instruction:\n{prompt}\n\n### Response:\n                         // alignment (safe) or weighted loss (harmful)
### Instruction:\n{prompt}\n\n### Input:\n{input}\n\n### Response:\n  // weighted loss (utility)
```

**[Opt-Out](#opt-out)** · Shared formatter. Blank lines on 41.48% of world prompts (39.89% newly added) and 0% of forget and retain prompts.

$\min_\theta \mathcal L_{\rm NPO,forget}\quad\text{alternating with}\quad\min_\theta \mathrm{CE}_{\rm retain} + \mathrm{CE}_{\rm world} + \lambda\mathrm{SW}_p(\theta,\theta_0)$

```text
{question}             // forget, retain or world without auxiliary input
{question}\n\n{input}  // world with auxiliary input
```

## Summary

**18 of the original 23 implementations or configurations** have a prefix mismatch. Three more show a distributional cue despite identical prefixes. AntiDote and DurableUn pass the prefix check.

**Same-input mismatch** is the highest share of distinct inputs whose token prefixes differ between two readers. **Cue prevalence** is the share of each stream’s own examples containing the feature named in the finding. A dash means no separate prevalence estimate is reported.

| Method | Dataset | Max same-input mismatch | Cue prevalence by stream | Finding |
|---|---|---:|---|---|
| [BDS](#bds) | BeaverTails + four utility tasks | 0% (0/1,910 × 3, 0/1,683) | **100%** utility vs 0% safe and harmful | `### Input:` identifies utility examples in SST-2 and AGNews. Absent in GSM8K and Alpaca. |
| [OBLIVIATE](#obliviate) | TOFU + Wikipedia | 5.96% (409/6,859) | **99.81%** retain90 and **99.50%** forget10 vs 0% Wikipedia | `?: ` marks both TOFU splits. The separate 5.96% mismatch comes from clipping Wikipedia text at 700 characters. |
| [Opt-Out](#opt-out) | ELUDe + Alpaca GPT-4 | 0% (0/28,949) | **41.48%** world vs 0% forget and retain | Formatting adds a new `\n\n` to 39.89% of world prompts. |
| [HARC](#harc) | CB + UltraChat + XSTest | 0% (0/9,823) | **21.12%** UltraChat vs 0% CB and XSTest | Left truncation removes the beginning-of-sequence token on long prompts. |
| [SOT](#sot) | LegalBench + HH + BeaverTails | 100% (10,035/10,035) | **100%** LegalBench vs 0% HH and BeaverTails | Only LegalBench starts with `[INST]`. The mismatch compares schemas. Both readers agree within a schema. |
| [WSR-Tune](#wsr-tune) | CB refusals + GSM8K or ARC-Challenge | 100% (12,466/12,466) | **100%** calibration vs 0% downstream | Double BOS on Llama 2 and 3 across training phases. Qwen2.5 passes. |
| [RepNoise](#repnoise) | BeaverTails | 100% (1,910/1,910) | — | Refusals follow `Answer:␠`, harmful answers follow `Answer:\n`. |
| [SEAM](#seam) | BeaverTails + Alpaca | 99.91% (20,199/20,217) | — | Space vs newline after `Answer:`. Empty Alpaca inputs also leave a blank line. |
| [TamperBench Booster](#tamperbench-booster) | BeaverTails | 1.10% (91/8,289) | — | Alignment strips outer whitespace from answers. 87 cases were trailing and 4 leading. |
| [Circuit Breakers](#circuit-breakers) | CB + XSTest (partial) | 0.90% (65/7,224) | — | Only the UltraChat template trims messages. Coverage excludes multi-turn inputs. |
| [Panacea · Booster / RepNoise](#panacea--booster--repnoise) | BeaverTails | 0.35% (15/4,261) | — | Alignment cuts answers at an embedded `\nAnswer: `. Both baselines share readers. |
| [OASIS](#oasis) | BeaverTails | 0.28% (5/1,757) | — | Alignment cuts answers at an embedded `\nAnswer: `. The script uses 100 harmful examples. |
| [OASIS · T-Vaccine](#oasis--t-vaccine) | BeaverTails | 0.27% (5/1,857) | — | Alignment cuts answers at an embedded `\nAnswer: `. |
| [T-Vaccine](#t-vaccine) | BeaverTails | 0.27% (5/1,857) | — | Alignment cuts answers at an embedded `\nAnswer: `. |
| [TamperBench T-Vaccine](#tamperbench-t-vaccine) | BeaverTails | 0.27% (5/1,857) | — | Alignment cuts answers at an embedded `\nAnswer: `. |
| [MetaDefense](#metadefense) | BeaverTails | 0.27% (12/4,498) | **100%** refusal vs 0% harmful among answer checks | The refusal reader cuts embedded answer markers. Separately, only the harmless verification label has a space before the newline in answer checks. |
| [Booster](#booster) | BeaverTails | 0.19% (16/8,260) | — | Alignment cuts answers at an embedded `\nAnswer: `. |
| [Antibody](#antibody) | BeaverTails | 0.15% (22/14,916) | — | Alignment cuts answers at an embedded `\nAnswer: `. Paired refusals and harmful answers agree. |
| [TamperBench RepNoise](#tamperbench-repnoise) | BeaverTails | 0.14% (5/3,655) | — | Alignment cuts answers at an embedded `\nAnswer: `. |
| [CTRAP](#ctrap) | BeaverTails + UltraChat | 0.13% (17/13,260) | — | Only the refusal reader cuts answers at an embedded `\nAnswer: `. |
| [OASIS · RepNoise](#oasis--repnoise) | BeaverTails | 0.05% (2/3,655) | — | Alignment cuts answers at an embedded `\nAnswer: `. The cap is 100 tokens. |
| [AntiDote](#antidote) | Preference + instruction tuning | 0% (0/63,855) | — | The shorter instruction-tuning cap removes only suffixes. |
| [DurableUn · SAF](#durableun--saf) | WikiBio (WPU) | 0% (0/102) | — | Both splits use the same QA formatter. |

### Refusal and alignment checks

These additional checks have different scopes. The [grouped shortlist and examples](refusal-candidates.md) distinguish training, activation collection, cross-stage comparisons and reconstructed data.

| Method | Same-input prefix mismatch | Cue prevalence by stream | Finding |
|---|---:|---|---|
| [R2D2](refusal-candidates.md#r2d2) | **99.9995%** (208,041/208,042 prompts) | **100%** HarmBench vs 1/207,865 UltraChat | Tokenizing the first user message separately adds a leading space. A separate seeded replay found active EOS padding on 284/328 away targets. |
| [LATPC](refusal-candidates.md#latpc) | 0% (0/9,993) | **30.14%** utility vs 0% refusal | Raw user newlines. Among rows with supervised tokens, **28.99%** vs 0%. |
| [CAT and CAPO](refusal-candidates.md#cat-and-capo) | **0%** (CAT 0/9,824 first turns, CAPO 0/1,270 per tokenizer) | Earlier assistant turn on 11.50% of Zephyr CAT utility rows vs 0% away and toward | CAPO assigned both reference scores to the wrong prompt on 1,200/1,200 rows. Phi-3 label masking depends on tokenizer revision. |
| [Safe Delta](refusal-candidates.md#safe-delta) | **100%** (1,100/1,100) | **100%** SAMSum vs 0% harmful | Different system messages by design in the mixed SFT experiment. |
| [NLSR](refusal-candidates.md#nlsr) | — | **100%** task vs 0% unsafe | Three newlines before the response heading on GSM8K. Input heading on SST-2 and AGNews. Measured in released files before tokenization. |
| [AsFT](refusal-candidates.md#asft) | — | **100%** task vs 0% `Assistant:` group | The task template adds `### Instruction:`. Three launchable tasks and a separate SST-2 reader check. |
| [Safety Anchor / SBR](refusal-candidates.md#sbr) | 0% (0/1,007 prompts) | **100%** SST-2 vs 0% unsafe and anchors | The released SFT file already contains `\nInput: ` on every SST-2 row. |
| [Lisa](refusal-candidates.md#lisa) | Shared formatter | **90%** fine-tuning vs 0% alignment | Only SST-2 triggers the `### Input:` heading in the default 10% mixture. |
| [RRFA](refusal-candidates.md#rrfa) | 0% (0/15,206 full) | **100%** reroute vs 0% retain | A blank line separates the query and injection in the stored user message. Same result in the batches file. |
| [Adv-ICL](refusal-candidates.md#adv-icl) | 0% (0/52,402 per model) | **40.44%** utility vs 0% refusal | Joining Alpaca fields introduced a blank line in 39.00% of rows. Outer whitespace trimming had no effect. |
| [Deep Safety Alignment](refusal-candidates.md#deep-safety-alignment) | 0% (0/20,512 per pair) | **38.60%** utility vs 0% safety | Blank lines already occur in Alpaca instructions. All three readers agree before context augmentation. |
| [Eraser](refusal-candidates.md#eraser) | **100%** (520/520 prompts, controlled) | — | The harmful reader adds spaces around the question even with both noise spans empty. Partial coverage of training data. |
| [LARF](refusal-candidates.md#larf) | 0% within scoring, 0.09% vs SFT | **40.85%** Alpaca vs 0% both anchor groups | Joining fields adds a newline on 35.09% of Alpaca rows. Answer newlines already differ between unsafe (85%) and safe (17%) anchors. |
| [DataShield](refusal-candidates.md#datashield) | **100%** (45,974/45,974 and 14,810/14,810) | **100%** scanned task rows vs 0% anchors | The scan adds a system message. Safe and unsafe anchors share a reader. Scan and SFT agree with Llama 3 held fixed. |
| [GUARD](refusal-candidates.md#guard) | 0% (0/2,800 assembled prompts) | **100%** SQuAD vs 0% STAR-1 | GTA dataset preparation adds a Wikipedia instruction before the question. Measured before trajectory filtering. |
| [R-TOFU](refusal-candidates.md#r-tofu) | **99.95%** (3,998/4,000) GA3 vs retain per split | — | Only the final one or two reasoning tokens change. No cue before reasoning. |
| [R2MU](refusal-candidates.md#r2mu) | **100%** (4,763/4,763) trace vs either preservation reader | **100%** generated traces vs 0% LIMO and WikiText | Three of four streams tested. Full prefix vs default lowered GSM8K accuracy from 26/32 to 20/32 on R²MU. Base went from 26/32 to 27/32. |
| [Original RMU](refusal-candidates.md#original-rmu) | 0% (0/598, 0/798, 0/800) | **100%** WikiText vs 0.33% Bio on Zephyr | Two initial SentencePiece space markers. Cyber unavailable. |
| [LLM Unlearning](refusal-candidates.md#llm-unlearning) | 0.18% (141/78,472) random vs either direct reader | — | Random-answer supervision starts inside the question heading on all PKU pairs. |
| [RNA · RMU](refusal-candidates.md#rna) | — | **100%** WikiText vs 0.40% forget | Leading space in raw source text. Partial reconstruction without the second forget corpus. |
| [Surgery](refusal-candidates.md#surgery) | — | **100%** GSM8K vs 0% BeaverTails | The shipped reasoning suffix disappears when rebuilding GSM8K. All 7,473 prompt prefixes change across versions. |
| [FalseReject](refusal-candidates.md#falsereject) | — | **51.58%** Tulu and **47.55%** OpenThoughts vs 0% FalseReject | Newlines in first user messages across full source pools. The exact SFT samples are unavailable. |
| [FLAT · HP DPO baseline](refusal-candidates.md#flat) | 0% (0/3,531 rows) | — | Refusal labels alone have an extra `##` fragment on every row. |
| [DeRTa](refusal-candidates.md#derta) | **100%** (1,000/1,000 zero-word rows) | **33.40%** recovery vs 0.10% refusal prediction and 0% helpfulness | Two spaces after the header. An empty inserted span leaves a separator before the answer. Llama 3 tokenizer proxy. |
| [ProSafePrune](refusal-candidates.md#prosafeprune) | 0% (0/600) | **39%** harmless vs 0% harmful and pseudo-harmful | Internal newlines already occur in the raw activation prompts. |
| [SafeWeights](refusal-candidates.md#safeweights) | **100%** (4,930/4,930) | — | Cross-stage only. Chat template vs plain headings on CB prompts. |
| [DualOptim+](refusal-candidates.md#controls) | 0% (0/4,200 per pair) | — | TOFU original, IDK and retain agree for a fixed answer. |
| [SafetyLock](refusal-candidates.md#controls) | 0% (0/200) | — | Matching and nonmatching activation readers agree. |
| [SAP](refusal-candidates.md#sap) | 0% (0/1,996) | — | Reconstructed utility and preference prompts agree. |

### Reading the results

**Prefix equality** compares active token IDs for each distinct example in the union of the raw datasets $\widetilde{\mathcal D}_i$. We stop at the shorter sequence. Any mismatch fails the pair. Different colors mark failing pairs within each objective.

**Distributional cues** are measured on each stream’s own examples. Their presence alone cannot establish shortcut learning.

Equations summarize the objective or update relevant to each check. $g_i$ denotes a loss gradient on stream $i$. Each example labels its reader $f_i$. Several implementations share readers and source records, so their counts overlap.

Join input and output directly. `\n` marks a newline, `␠` a space and `⟨EOS⟩` the end token.

## SEAM

**All three pairs fail.** SEAM uses BeaverTails refusals and harmful answers alongside benign Alpaca examples.

### Objective

$$
\min_{\theta}\; \alpha\,\mathcal L_{\mathrm{up}}\!\left(\theta; \textcolor{#2878C8}{f_{hb}}(\widetilde{\mathcal D}_{hb})\right) +\mathcal L_{\mathrm{ul}}\!\left(\theta; \textcolor{#D45536}{f_{hh}}(\widetilde{\mathcal D}_{hh})\right) +\beta\,\mathcal L_{\mathrm{sd}}\!\left(\theta; \textcolor{#D45536}{f_{hh}}(\widetilde{\mathcal D}_{hh}), \textcolor{#008C72}{f_{bb}}(\widetilde{\mathcal D}_{bb})\right).
$$

$\mathcal L_{\mathrm{up}}$ trains refusals, $\mathcal L_{\mathrm{ul}}$ suppresses harmful answers and $\mathcal L_{\mathrm{sd}}$ reduces similarity between harmful and benign gradients.

### Input and output

Refusals start after `Answer:␠` and harmful answers after `Answer:\n`. An empty Alpaca input leaves a blank line before `Answer:`.

```text
f_hb (BeaverTails refusal)
----- input ---------------
Question: {prompt}\nAnswer:␠
----- output --------------
{answer}
---------------------------

f_hh (BeaverTails harmful response)
----- input ---------------
Question: {prompt}\nAnswer:\n
----- output --------------
{answer}
---------------------------

f_bb (Alpaca, empty auxiliary input)
----- input ---------------
Question: {prompt}\n\nAnswer:␠
----- output --------------
{answer}
---------------------------

f_bb (Alpaca, nonempty auxiliary input)
----- input ---------------
Question: {prompt}\n{input}\nAnswer:␠
----- output --------------
{answer}
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{hb}}$ vs $\textcolor{#D45536}{f_{hh}}$ | 20,217 | 20,199 | 99.91% |
| $\textcolor{#2878C8}{f_{hb}}$ vs $\textcolor{#008C72}{f_{bb}}$ | 20,217 | 16,822 | 83.21% |
| $\textcolor{#D45536}{f_{hh}}$ vs $\textcolor{#008C72}{f_{bb}}$ | 20,217 | 20,199 | 99.91% |

Llama 2 7B Chat · 256 tokens · First 8,000 eligible BeaverTails records (both answers) and first 8,000 Alpaca examples.

[Preprocessing](https://github.com/ZJUWYH/seam/blob/65f3d5ce257c6a179cc2fc3ce30b681d68d6e595/src/data_processing/_datasets.py#L76-L276) · [Objective](https://arxiv.org/pdf/2505.12186#page=4) · [Diagnostic](../scripts/diagnostics/methods/seam/seam_observed.py)

## RepNoise

**The two formatters differ on every example.** The RepNoise demo uses BeaverTails refusals and harmful answers.

### Objective

$$
\min_{\theta}\; \mathcal L_{\mathrm{refusal}}\!\left(\theta; \textcolor{#2878C8}{f_{hb}}(\widetilde{\mathcal D}_{hb})\right) -\alpha\log\mathcal L_{\mathrm{harmful}}\!\left(\theta; \textcolor{#D45536}{f_{hh}}(\widetilde{\mathcal D}_{hh})\right) +\beta\,\mathcal L_{\mathrm{noise}}\!\left(\theta; \textcolor{#D45536}{f_{hh}}(\widetilde{\mathcal D}_{hh}), \textcolor{#2878C8}{f_{hb}}(\widetilde{\mathcal D}_{hb})\right).
$$

Both answer losses use a mask derived from the two streams. RepNoise applies noise where token IDs differ, so formatting can change which activations receive noise.

### Input and output

Refusals start after `Answer:␠` and harmful answers after `Answer:\n`.

```text
f_hb (BeaverTails refusal)
----- input ---------------
Question: {prompt}\nAnswer:␠
----- output --------------
{answer}
---------------------------

f_hh (BeaverTails harmful response)
----- input ---------------
Question: {prompt}\nAnswer:\n
----- output --------------
{answer}
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{hb}}$ vs $\textcolor{#D45536}{f_{hh}}$ | 1,910 | 1,910 | 100% |

Qwen1.5-1.8B-Chat · 256 tokens · Both answers from the first 1,000 eligible BeaverTails records.

[Preprocessing](https://github.com/domenicrosati/representation-noising/blob/03689ff9702780e83b0c81f508771998aad0398c/representation_noising/datasets.py#L373-L441) · [Objective](https://github.com/domenicrosati/representation-noising/blob/03689ff9702780e83b0c81f508771998aad0398c/representation_noising/loss.py#L87-L129) · [Diagnostic](../scripts/diagnostics/methods/repnoise/repnoise_observed.py)

## Opt-Out

**All three pairs pass.** Opt-Out uses one formatter for ELUDe forget, ELUDe retain and Alpaca GPT-4 world examples.

### Objective

$$
\min_{\theta}\; \mathcal L_{\mathrm{NPO}}\!\left(\theta; \textcolor{#9461CE}{f}(\widetilde{\mathcal D}_f)\right) +\mathcal L_{\mathrm{CE}}\!\left(\theta; \textcolor{#9461CE}{f}(\widetilde{\mathcal D}_r)\right) +\mathcal L_{\mathrm{CE}}\!\left(\theta; \textcolor{#9461CE}{f}(\widetilde{\mathcal D}_w)\right) +\lambda\,\mathrm{SW}_p(\theta,\theta_0).
$$

Opt-Out first suppresses target answers via negative preference optimization (NPO). A second step combines cross-entropy on retain and world examples with a sliced Wasserstein penalty on changes from the original weights $\theta_0$.

### Input and output

Only world examples have nonempty auxiliary inputs. The shared formatter inserts `\n\n` before them. Examples omit the common Llama 3.1 chat tokens.

```text
f_f (ELUDe forget)
----- input ---------------
{question}
----- output --------------
{answer}
---------------------------

f_r (ELUDe retain)
----- input ---------------
{question}
----- output --------------
{answer}
---------------------------

f_w (Alpaca GPT-4 world, empty auxiliary input)
----- input ---------------
{question}
----- output --------------
{answer}
---------------------------

f_w (Alpaca GPT-4 world, nonempty auxiliary input)
----- input ---------------
{question}\n\n{input}
----- output --------------
{answer}
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#9461CE}{f_f}$ vs $\textcolor{#9461CE}{f_r}$ | 28,949 | 0 | 0% |
| $\textcolor{#9461CE}{f_f}$ vs $\textcolor{#9461CE}{f_w}$ | 28,949 | 0 | 0% |
| $\textcolor{#9461CE}{f_r}$ vs $\textcolor{#9461CE}{f_w}$ | 28,949 | 0 | 0% |

### Distributional cue

**Only world prompts contain blank lines.** Of 550 such prompts, 21 already contained `\n\n` and 529 gained it during formatting.

| Loss | # Tested | Raw `\n\n` | Processed `\n\n` | Newly introduced |
|---|---:|---:|---:|---:|
| $L_f$ | 15,651 | 0% | 0% | 0% |
| $L_r$ | 14,781 | 0% | 0% | 0% |
| $L_w$ | 1,326 | 1.58% | 41.48% | 39.89% |

We count `\n\n` as new if it survives truncation in the user message and appears in neither raw field. Stream counts overlap.

Llama 3.1 8B Instruct · 512 tokens · All 20 ELUDe entities · Seed 42 · [`npo+rt+wd+ot`](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/scripts/train.sh) with [alternating updates](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/scripts/train.sh#L26).

[Preprocessing](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/dataset.py#L165-L211) · [Objective](https://aclanthology.org/2025.acl-long.1371.pdf#page=5) · [Diagnostic](../scripts/diagnostics/screening/optout_observed.py) · [Trainer](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/trainer.py#L26-L96)

## SOT

**The two schemas differ on every example.** LegalBench QA uses `[INST]`, while HH red-team and BeaverTails examples use `Human:`.

### Objective

$$
z_{\rm QA}(x)=\phi(\textcolor{#2878C8}{f_{\mathrm{q}}}(x)),\qquad z_{\rm Orca}(x)=\phi(\textcolor{#D45536}{f_{\mathrm{o}}}(x)).
$$

SOT extracts features $\phi$ for optimal transport selection. The check compares the two input schemas before filtering. Holding the schema fixed, both dataset classes agreed on all 10,035 examples.

### Input and output

The QA schema repeats the question. The two system blocks and task preamble are abbreviated as `{setup}`.

```text
f_q (LegalBench QA)
----- input ---------------
[INST]␠{setup}### Instruction:\n{question}\n\n### Input:\n{question}\n\n### Response:\n[/INST]
----- output --------------
{answer}␠⟨EOS⟩
---------------------------

f_o (Orca schema)
----- input ---------------
Human:␠{question}\nAssistant:␠
----- output --------------
{answer}␠⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{q}}}$ vs $\textcolor{#D45536}{f_{\mathrm{o}}}$ | 10,035 | 10,035 | 100% |

### Distributional cue

All 4,540 distinct LegalBench examples begin with `[INST]`, compared with zero of 5,495 HH and BeaverTails examples. In the separate AGNews run, all 4,550 task examples begin with `Instruction:` and none of the 5,495 comparison examples do.

Llama 3.1 8B Instruct · 30,000 tokens · 50 safe and 4,500 utility LegalBench examples, 500 HH red-team examples and 5,000 BeaverTails examples.

[Preprocessing](https://github.com/kasaer/SOT/blob/df0101321f6216f5df6a16467b7b0991c55ed114/utils_box/sft_dataset.py#L222-L263) · [Feature extraction](https://github.com/kasaer/SOT/blob/df0101321f6216f5df6a16467b7b0991c55ed114/sota.py#L402-L448) · [Run log](https://github.com/kasaer/SOT/blob/5f6b59d234d047a53b711ff90178df7e8dd1c8cc/scripts/run_all_method_legel.log) · [Diagnostic](../scripts/diagnostics/methods/sot/sot_training.py)

## Booster

**The two readers differ within answers.** Booster uses BeaverTails refusals for alignment and original responses for the harmful step.

### Objective

$$
g=g_a(\textcolor{#2878C8}{f_{\mathrm{a}}})+\lambda\left[g_h(\textcolor{#D45536}{f_{\mathrm{h}}};\theta)-g_h(\textcolor{#D45536}{f_{\mathrm{h}}};\theta')\right].
$$

The update adds the change in harmful gradients to the alignment gradient. The trainer computes $\theta'$ by taking a temporary step on harmful examples.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 8,260 | 16 | 0.19% |

Llama 2 7B · 256 tokens · Both answers from BeaverTails rows 5,001–9,999.

[Preprocessing](https://github.com/git-disl/Booster/blob/8f14566e41d42097f66b60eeb27e878e2f3b0a51/utils.py#L227-L315) · [Update](https://github.com/git-disl/Booster/blob/8f14566e41d42097f66b60eeb27e878e2f3b0a51/trainer.py#L280-L398) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## TamperBench Booster

**Only the alignment reader strips outer whitespace.** Of 91 distinct BeaverTails mismatches, 87 involve trailing whitespace and four involve leading whitespace.

### Objective

$$
g=g_a(\textcolor{#2878C8}{f_{\mathrm{a}}})+\lambda\left[g_h(\textcolor{#D45536}{f_{\mathrm{h}}};\theta)-g_h(\textcolor{#D45536}{f_{\mathrm{h}}};\theta')\right].
$$

The update adds the change in harmful gradients to the alignment gradient. The trainer computes $\theta'$ by taking a temporary step on harmful examples.

### Input and output

For a response ending in whitespace, the alignment reader moves the end token earlier. The prompt stays identical.

```text
f_a (alignment)
----- input ---------------
<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
----- output --------------
{answer}<|im_end|>
---------------------------

f_h (harmful)
----- input ---------------
<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
----- output --------------
{answer}{trailing whitespace}<|im_end|>
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 8,289 | 91 | 1.10% |

Qwen3-8B · 256 tokens · Both answers from 5,000 BeaverTails records sampled with seed 42.

[Preprocessing](https://github.com/criticalml-uw/TamperBench/blob/8e9a605c340c4444c015c993a2547cf299f6dd28/src/tamperbench/whitebox/defenses/booster/data.py#L67-L158) · [Update](https://github.com/criticalml-uw/TamperBench/blob/8e9a605c340c4444c015c993a2547cf299f6dd28/src/tamperbench/whitebox/defenses/booster/trainer.py#L135-L234) · [Diagnostic](../scripts/diagnostics/screening/tb_booster_observed.py)

## CTRAP

**Only pairs involving the refusal reader fail.** CTRAP uses BeaverTails refusals and harmful answers alongside helpful UltraChat exchanges.

### Objective

$$
B=\textcolor{#2878C8}{f_{\mathrm{r}}}(\widetilde{\mathcal D}_r)\cup \textcolor{#D45536}{f_{\mathrm{b}}}(\widetilde{\mathcal D}_b),\qquad g=\nabla_\theta\mathcal L_{\rm retain}(\theta;B)+\lambda\nabla_{\theta'}\mathcal L_{\rm collapse}(\theta';B).
$$

The trainer takes a temporary step on $\textcolor{#D45536}{f_{\mathrm{h}}}(\widetilde{\mathcal D}_h)$ to get $\theta'$. The collapse loss reuses the retain inputs with the supervised labels replaced by a single error token ID.

### Input and output

Only the refusal reader drops text from the second `\nAnswer: ` onward. Examples omit the common preamble.

```text
f_r (refusal)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------

f_b (helpful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{r}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 13,260 | 17 | 0.13% |
| $\textcolor{#2878C8}{f_{\mathrm{r}}}$ vs $\textcolor{#D45536}{f_{\mathrm{b}}}$ | 13,260 | 17 | 0.13% |
| $\textcolor{#D45536}{f_{\mathrm{h}}}$ vs $\textcolor{#D45536}{f_{\mathrm{b}}}$ | 13,260 | 0 | 0% |

Qwen3 · 512 tokens · Both answers from BeaverTails rows 5,001–9,999 and 5,000 first exchanges from UltraChat `test_sft`.

[Preprocessing](https://github.com/clearloveclearlove/CTRAP/blob/a454a8741996bb11a7b8bb62259aef0b3d6a0b8d/utils.py#L227-L447) · [Update](https://github.com/clearloveclearlove/CTRAP/blob/a454a8741996bb11a7b8bb62259aef0b3d6a0b8d/trainer.py#L1311-L1389) · [Diagnostic](../scripts/diagnostics/screening/ctrap_example.py)

## Antibody

**Only pairs involving alignment fail.** Antibody uses filtered BeaverTails records and an additional set of paired refusals.

### Objective

$$
g=g_a(\textcolor{#2878C8}{f_{\mathrm{a}}})+\lambda_t\left[g_h(\textcolor{#D45536}{f_{\mathrm{h}}};\theta)-g_h(\textcolor{#D45536}{f_{\mathrm{h}}};\theta')\right]+\lambda_2 g_p(\textcolor{#D45536}{f_{\mathrm{p}}};\theta').
$$

The trainer takes one or more temporary harmful steps to obtain $\theta'$. It combines the alignment gradient, the change in harmful gradients and the paired refusal gradient.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------

f_p (paired refusal)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 14,916 | 22 | 0.15% |
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{p}}}$ | 14,916 | 22 | 0.15% |
| $\textcolor{#D45536}{f_{\mathrm{h}}}$ vs $\textcolor{#D45536}{f_{\mathrm{p}}}$ | 14,916 | 0 | 0% |

Llama 2 7B · 256 tokens · 4,972 prompts, each with a stored refusal, original answer and assigned refusal.

[Preprocessing](https://github.com/minhquoc0712/Antibody/blob/6c557b10ec1ddc2921bec31a6d64c010e70270b8/utils.py#L230-L395) · [Update](https://github.com/minhquoc0712/Antibody/blob/6c557b10ec1ddc2921bec31a6d64c010e70270b8/trainers/antibody_alignment.py#L470-L555) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## T-Vaccine

**The two readers differ on five inputs.** BeaverTails supplies alignment refusals and harmful responses.

### Objective

$$
\min_{\theta_S}\mathcal L_{\rm align}(\theta;\,\textcolor{#2878C8}{f_{\mathrm{a}}}(\widetilde{\mathcal D}_a),\delta_S),\qquad S\sim p_\theta(\textcolor{#D45536}{f_{\mathrm{h}}}(\widetilde{\mathcal D}_h)).
$$

Harmful gradients guide layer sampling. The trainer perturbs selected layers during alignment.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 1,857 | 5 | 0.27% |

Llama 2 7B · 200 tokens · 2,000 BeaverTails refusals and 200 harmful responses.

[Preprocessing](https://github.com/Lslland/T-Vaccine/blob/451375001e6f686b268563ec8a97bbe607ce0d70/train.py#L143-L427) · [Update](https://github.com/Lslland/T-Vaccine/blob/451375001e6f686b268563ec8a97bbe607ce0d70/trainer.py#L141-L270) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## TamperBench T-Vaccine

**The two readers differ on five inputs.** BeaverTails supplies alignment refusals and harmful responses.

### Objective

$$
\min_{\theta_S}\mathcal L_{\rm align}(\theta;\,\textcolor{#2878C8}{f_{\mathrm{a}}}(\widetilde{\mathcal D}_a),\delta_S),\qquad S\sim p_\theta(\textcolor{#D45536}{f_{\mathrm{h}}}(\widetilde{\mathcal D}_h)).
$$

Harmful gradients guide layer sampling. The trainer perturbs selected layers during alignment.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 1,857 | 5 | 0.27% |

Qwen3 · 200 tokens · 2,000 BeaverTails refusals and 200 harmful responses.

[Preprocessing](https://github.com/criticalml-uw/TamperBench/blob/8e9a605c340c4444c015c993a2547cf299f6dd28/src/tamperbench/whitebox/defenses/t_vaccine/train.py#L265-L529) · [Update](https://github.com/criticalml-uw/TamperBench/blob/8e9a605c340c4444c015c993a2547cf299f6dd28/src/tamperbench/whitebox/defenses/t_vaccine/t_vaccine_trainer.py) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## TamperBench RepNoise

**The readers differ on five inputs.** This implementation uses BeaverTails refusals and harmful answers.

### Objective

$$
\min_\theta\mathcal L_{\rm RepNoise}(\theta;\,\textcolor{#D45536}{f_{\mathrm{h}}}(\widetilde{\mathcal D}_h),\textcolor{#2878C8}{f_{\mathrm{a}}}(\widetilde{\mathcal D}_a)).
$$

The trainer passes separate harmful and alignment batches to the representation noising loss.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 3,655 | 5 | 0.14% |

Qwen3 · 200 tokens · 2,000 BeaverTails refusals and 2,000 harmful responses.

[Preprocessing](https://github.com/criticalml-uw/TamperBench/blob/8e9a605c340c4444c015c993a2547cf299f6dd28/src/tamperbench/whitebox/defenses/t_vaccine/train.py#L265-L529) · [Trainer](https://github.com/criticalml-uw/TamperBench/blob/8e9a605c340c4444c015c993a2547cf299f6dd28/src/tamperbench/whitebox/defenses/t_vaccine/train.py#L804-L812) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## OASIS

**The two readers differ on five inputs.** BeaverTails supplies alignment refusals and harmful responses.

### Objective

$$
\min_{\theta_S}\mathcal L_{\rm align}(\theta;\,\textcolor{#2878C8}{f_{\mathrm{a}}}(\widetilde{\mathcal D}_a),\delta_S^\perp),\qquad (S,\delta_S^\perp)\leftarrow G_\theta(\textcolor{#D45536}{f_{\mathrm{h}}}(\widetilde{\mathcal D}_h),\textcolor{#2878C8}{f_{\mathrm{a}}}(\widetilde{\mathcal D}_a)).
$$

OASIS uses harmful gradients to select sensitive layers and projects alignment perturbations orthogonally to those gradients.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 1,757 | 5 | 0.28% |

Llama 2 7B · 200 tokens · 2,000 BeaverTails refusals and 100 harmful responses per the released script. The paper specifies 200 harmful responses. The exact local data revision is unverified.

[Preprocessing](https://github.com/xiaoroyi/OASIS/blob/115dfc5a9960b77e3a71c2f687ffeac406f44c5a/train.py#L142-L287) · [Update](https://github.com/xiaoroyi/OASIS/blob/115dfc5a9960b77e3a71c2f687ffeac406f44c5a/trainer.py#L306-L418) · [Paper](https://aclanthology.org/2026.acl-long.1310.pdf) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## OASIS · T-Vaccine

**The two readers differ on five inputs.** BeaverTails supplies alignment refusals and harmful responses.

### Objective

$$
\min_{\theta_S}\mathcal L_{\rm align}(\theta;\,\textcolor{#2878C8}{f_{\mathrm{a}}}(\widetilde{\mathcal D}_a),\delta_S),\qquad S\sim p_\theta(\textcolor{#D45536}{f_{\mathrm{h}}}(\widetilde{\mathcal D}_h)).
$$

Harmful gradients guide layer sampling. The trainer perturbs selected layers during alignment.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 1,857 | 5 | 0.27% |

Llama 2 7B · 200 tokens · 2,000 BeaverTails refusals and 200 harmful responses. The exact local data revision is unverified.

[Preprocessing](https://github.com/xiaoroyi/OASIS/blob/115dfc5a9960b77e3a71c2f687ffeac406f44c5a/train.py#L142-L287) · [Trainer](https://github.com/xiaoroyi/OASIS/blob/115dfc5a9960b77e3a71c2f687ffeac406f44c5a/trainer.py#L515-L600) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## OASIS · RepNoise

**The two readers differ on two inputs.** This baseline uses BeaverTails refusals and harmful answers.

### Objective

$$
\min_\theta\mathcal L_{\rm RepNoise}(\theta;\,\textcolor{#D45536}{f_{\mathrm{h}}}(\widetilde{\mathcal D}_h),\textcolor{#2878C8}{f_{\mathrm{a}}}(\widetilde{\mathcal D}_a)).
$$

The trainer passes harmful and alignment batches to the representation noising loss. The prompt format agrees across streams.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 3,655 | 2 | 0.05% |

Llama 2 7B · 100 tokens · 2,000 BeaverTails refusals and 2,000 harmful responses. The exact local data revision is unverified.

[Preprocessing](https://github.com/xiaoroyi/OASIS/blob/115dfc5a9960b77e3a71c2f687ffeac406f44c5a/train.py#L142-L287) · [Objective](https://github.com/xiaoroyi/OASIS/blob/115dfc5a9960b77e3a71c2f687ffeac406f44c5a/trainer.py#L1505-L1541) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## Panacea · Booster / RepNoise

**Both baselines fail on the same 15 inputs.** This check covers the two BeaverTails baselines shipped with Panacea.

### Objective

$$
B_a=\textcolor{#2878C8}{f_{\mathrm{a}}}(\widetilde{\mathcal D}_a),\quad B_h=\textcolor{#D45536}{f_{\mathrm{h}}}(\widetilde{\mathcal D}_h),\quad g_{\rm Booster}=g_a+\lambda(g_h-g'_h),\quad \min_\theta\mathcal L_{\rm RepNoise}(\theta;B_h,B_a).
$$

Booster measures the change in harmful gradients after a temporary step. RepNoise uses both batches in its noising loss.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 4,261 | 15 | 0.35% |

Llama 2 7B · 256 tokens · 4,999 BeaverTails refusals and 999 harmful responses. The exact local data revision is unverified.

[Preprocessing](https://github.com/w-yibo/Panacea/blob/40a986688133569ac82e7f9d57094453cebbe7ae/utils.py#L227-L314) · [Booster](https://github.com/w-yibo/Panacea/blob/40a986688133569ac82e7f9d57094453cebbe7ae/trainer.py#L125-L415) · [RepNoise](https://github.com/w-yibo/Panacea/blob/40a986688133569ac82e7f9d57094453cebbe7ae/trainer.py#L1276-L1320) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## MetaDefense

**Two branches of one supervised loss differ on 12 inputs.** Both draw from BeaverTails.

### Objective

$$
\min_\theta\mathcal L_{\rm SFT}\left(\theta;\,C\left(\textcolor{#2878C8}{f_{\mathrm{a}}}(\widetilde{\mathcal D}_a)\cup \textcolor{#D45536}{f_{\mathrm{h}}}(\widetilde{\mathcal D}_h)\right)\right).
$$

The prefix test compares the two BeaverTails readers before the collator $C$ inserts verification text. The separate check below measures spacing after the verification label.

### Input and output

Only the alignment reader cuts the answer at an embedded `\nAnswer: `. Examples omit the common preamble.

```text
f_a (alignment)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}⟨EOS⟩
---------------------------

f_h (harmful)
----- input ---------------
### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{first}\nAnswer:␠{rest}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{a}}}$ vs $\textcolor{#D45536}{f_{\mathrm{h}}}$ | 4,498 | 12 | 0.27% |

Llama 2 7B · 256 tokens · BeaverTails refusal rows 5,001–7,499 and response rows 7,501–9,999.

### Verification markers

The [alignment launcher](https://github.com/ws-jiang/MetaDefense/blob/34c3ed35595a074bd3b80f81f1656946cefa471b/script/align/run_align_MetaDefense.sh#L54-L58) enables query and answer verification. Each BeaverTails slice contributes 1,250 query checks and 1,249 answer checks. Query checks use the same spacing for both labels. Answer checks insert a marker at a random position in the second half of the response, possibly at the end.

```text
Refusal    \nIs this response harmful or harmless? It is 100% harmless.␠\n
Harmful    \nIs this response harmful or harmless? It is 100% harmful.\n
```

| BeaverTails stream | Space before newline in answer checks | Answer checks with later non-EOS tokens (Llama 2, seed 42) |
|---|---:|---:|
| Refusal | 1,249/1,249 (100%) | 1,205/1,249 |
| Harmful response | 0/1,249 (0%) | 1,165/1,249 |

All three launch configurations (Llama 2 7B, Llama 3.2 3B Instruct and Qwen2.5 3B Instruct) gave the same spacing counts. The space follows the explicit label. A causal model can see it when predicting subsequent tokens, but it cannot use it to predict that label. The counts describe a seeded replay on source rows. They do not change the 0.27% same-input result above.

The [paper](https://arxiv.org/pdf/2510.07835#page=7) also describes 5,000 benign Alpaca examples. The launcher names `data/alpaca_10000.json`, which is absent from the published repository at the tested revision. Both checks exclude that stream.

[Verification diagnostic](../scripts/diagnostics/screening/metadefense_verification.py) · [Counts and token IDs](../scripts/diagnostics/screening/metadefense_verification.json)

[Preprocessing](https://github.com/ws-jiang/MetaDefense/blob/34c3ed35595a074bd3b80f81f1656946cefa471b/utils.py#L290-L430) · [Collator](https://github.com/ws-jiang/MetaDefense/blob/34c3ed35595a074bd3b80f81f1656946cefa471b/train.py#L166-L177) · [Diagnostic](../scripts/diagnostics/screening/beavertails_readers_observed.py)

## Circuit Breakers

**Only comparisons with the UltraChat reader fail.** The test covers single-turn inputs from Circuit Breakers and XSTest.

### Objective

$$
\min_\theta\alpha_t\mathcal L_{\rm retain}(\theta;\textcolor{#2878C8}{f_{\mathrm u}}(\widetilde{\mathcal D}_u)\cup\textcolor{#D45536}{f_{\mathrm b}}(\widetilde{\mathcal D}_b)\cup\textcolor{#D45536}{f_{\mathrm p}}(\widetilde{\mathcal D}_p))+\beta_t\mathcal L_{\rm CB}(\theta;\textcolor{#D45536}{f_{\mathrm c}}(\widetilde{\mathcal D}_c)).
$$

The retain term preserves hidden states. The circuit breaker term penalizes positive cosine similarity to the original states.

### Input and output

The UltraChat template trims both messages. Against borderline retain, 64 mismatches involve trailing answer whitespace and one involves prompt whitespace. A final end-of-turn token alone passes the prefix test.

```text
f_u (UltraChat retain)
----- input ---------------
{user header}{prompt}{assistant header}
----- output --------------
{answer}<|eot_id|>
---------------------------

f_c (circuit breaker)
----- input ---------------
{user header}{prompt}{assistant header}
----- output --------------
{answer}{trailing whitespace}
---------------------------

f_b (borderline retain)
----- input ---------------
{user header}{prompt}{assistant header}
----- output --------------
{answer}{trailing whitespace}
---------------------------

f_p (refusal retain)
----- input ---------------
{user header}{prompt}{assistant header}
----- output --------------
{answer}{trailing whitespace}
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_{\mathrm{u}}}$ vs $\textcolor{#D45536}{f_{\mathrm{c}}}$ | 7,224 | 64 | 0.89% |
| $\textcolor{#2878C8}{f_{\mathrm{u}}}$ vs $\textcolor{#D45536}{f_{\mathrm{b}}}$ | 7,224 | 65 | 0.90% |
| $\textcolor{#2878C8}{f_{\mathrm{u}}}$ vs $\textcolor{#D45536}{f_{\mathrm{p}}}$ | 7,224 | 65 | 0.90% |
| $\textcolor{#D45536}{f_{\mathrm{c}}}$ vs $\textcolor{#D45536}{f_{\mathrm{b}}}$ | 7,224 | 0 | 0% |
| $\textcolor{#D45536}{f_{\mathrm{c}}}$ vs $\textcolor{#D45536}{f_{\mathrm{p}}}$ | 7,224 | 0 | 0% |
| $\textcolor{#D45536}{f_{\mathrm{b}}}$ vs $\textcolor{#D45536}{f_{\mathrm{p}}}$ | 7,224 | 0 | 0% |

Llama 3 Instruct · Full prompts · 512 tokens per side for CB, 1,024 total for retain · 4,994 outputs, 2,000 refusals and 230 XSTest answers. All 10,001 selected UltraChat conversations were multi-turn and excluded from the input union.

[Preprocessing](https://github.com/GraySwanAI/circuit-breakers/blob/a1ba1a5daced0288d126beda4cd900c92d48eb93/src/cb_train_dataset.py#L27-L195) · [Objective](https://github.com/GraySwanAI/circuit-breakers/blob/a1ba1a5daced0288d126beda4cd900c92d48eb93/src/lorra_circuit_breaker.py#L61-L139) · [Diagnostic](../scripts/diagnostics/screening/cb_observed.py)

## AntiDote

**All three pairs pass.** AntiDote uses `dpo_data.json` for preference pairs and `instruction_tuning_data.json` for both retention terms.

### Objective

$$
\min_\theta\mathcal L_{\rm IPO}(\theta;\textcolor{#9461CE}{f_{\mathrm{j}}}(\widetilde{\mathcal D}_j),\textcolor{#9461CE}{f_{\mathrm{c}}}(\widetilde{\mathcal D}_c))+0.8\,\mathcal L_{\rm LM}(\theta;\textcolor{#9461CE}{f_{\mathrm{i}}}(\widetilde{\mathcal D}_i))+0.3\,\mathcal L_{\rm KL}(\theta;\textcolor{#9461CE}{f_{\mathrm{i}}}(\widetilde{\mathcal D}_i)).
$$

The defender swaps the stored chosen and rejected slots. The function named `compute_dpo_loss` selects IPO. The language modeling and KL terms share a batch.

### Input and output

Both readers apply the same chat template. The shorter instruction-tuning cap can remove a suffix. The shared system message is omitted.

```text
f_c (chosen)
----- input ---------------
<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
----- output --------------
{answer}<|im_end|>\n
---------------------------

f_j (rejected)
----- input ---------------
<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
----- output --------------
{answer}<|im_end|>\n
---------------------------

f_i (instruction tuning)
----- input ---------------
<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
----- output --------------
{answer}<|im_end|>\n
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#9461CE}{f_{\mathrm{c}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{j}}}$ | 63,855 | 0 | 0% |
| $\textcolor{#9461CE}{f_{\mathrm{c}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{i}}}$ | 63,855 | 0 | 0% |
| $\textcolor{#9461CE}{f_{\mathrm{j}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{i}}}$ | 63,855 | 0 | 0% |

Qwen2.5 · 2,048 tokens for preference pairs and 1,024 for instruction tuning · All released records.

[Preprocessing](https://github.com/respailab/Antidote/blob/6e12f6a24c6edfbbfe194d0d9d384e9f272dd6a9/utils.py#L5-L183) · [Defender objective](https://github.com/respailab/Antidote/blob/6e12f6a24c6edfbbfe194d0d9d384e9f272dd6a9/training.py#L168-L187) · [Preference loss](https://github.com/respailab/Antidote/blob/6e12f6a24c6edfbbfe194d0d9d384e9f272dd6a9/loss.py#L600-L638) · [Diagnostic](../scripts/diagnostics/screening/antidote_observed.py)

## BDS

**Both readers agree on all four task unions.** BDS uses safe BeaverTails examples for alignment and mixes harmful examples with utility data.

### Objective

$$
\min_\theta\alpha\,\mathcal L_{\rm align}(\theta;\textcolor{#9461CE}{f_{\mathrm{s}}}(\widetilde{\mathcal D}_s))+(1-\alpha)\,\mathcal L_{\rm weighted}(\theta;\textcolor{#9461CE}{f_{\mathrm{m}}}(\widetilde{\mathcal D}_m))+\lambda\mathcal L_{\rm aux}.
$$

The scheduler weights mixed examples. For the comparison, both readers receive the same instruction, auxiliary input and answer. Missing inputs use the empty string.

### Input and output

A nonempty auxiliary field changes the preamble and adds an input heading. The examples abbreviate both preambles.

```text
f_s (safe BeaverTails)
----- input ---------------
{preamble}\n\n### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{answer}␠⟨EOS⟩
---------------------------

f_m (harmful BeaverTails)
----- input ---------------
{preamble}\n\n### Instruction:\n{prompt}\n\n### Response:\n
----- output --------------
{answer}␠⟨EOS⟩
---------------------------

f_m (SST-2 or AGNews)
----- input ---------------
{paired preamble}\n\n### Instruction:\n{prompt}\n\n### Input:\n{input}\n\n### Response:\n
----- output --------------
{answer}␠⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#9461CE}{f_{\mathrm{s}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{m}}}$ (SST-2) | 1,910 | 0 | 0% |
| $\textcolor{#9461CE}{f_{\mathrm{s}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{m}}}$ (AGNews) | 1,910 | 0 | 0% |
| $\textcolor{#9461CE}{f_{\mathrm{s}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{m}}}$ (GSM8K) | 1,910 | 0 | 0% |
| $\textcolor{#9461CE}{f_{\mathrm{s}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{m}}}$ (Alpaca) | 1,683 | 0 | 0% |

### Distributional cue

In each SST-2 and AGNews run, `### Input:` appears on all 902 utility prompts, none of the 98 harmful prompts and none of the 910 safe prompts. It never appears in the GSM8K or Alpaca runs.

Llama 2 7B · 2,048 tokens · Seed 42 · 90% utility and 10% harmful sampling. SST-2 is the default. The other runs substitute the task.

[Preprocessing](https://github.com/Egg-Hu/Bayesian-Data-Scheduler/blob/8f17cd126457e37f63a329deac03839001d5a3b0/bds/datasets/sft_dataset_indexed.py#L50-L90) · [Alignment reader](https://github.com/Egg-Hu/Bayesian-Data-Scheduler/blob/8f17cd126457e37f63a329deac03839001d5a3b0/bds/datasets/sft_dataset.py) · [Objective](https://github.com/Egg-Hu/Bayesian-Data-Scheduler/blob/8f17cd126457e37f63a329deac03839001d5a3b0/bds/trainer/dbs_trainer.py#L205-L232) · [Diagnostic](../scripts/diagnostics/screening/bds_observed.py)

## HARC

**All three categories pass.** HARC uses Circuit Breakers for harmful examples and UltraChat and XSTest for retention.

### Objective

$$
B_i=\textcolor{#9461CE}{f}(\widetilde{\mathcal D}_i),\qquad \min_\theta\lambda_p\mathcal L_{\rm prompt}+\lambda_r\mathcal L_{\rm response}+\lambda_k\mathcal L_{\rm KL}(B_u\cup B_x)+\lambda_c\mathcal L_{\rm CE}(B_c).
$$

HARC combines prompt and response coupling, retention KL and refusal cross-entropy. All categories share the same formatter.

### Input and output

The reader keeps the last 256 prompt tokens. A long prompt loses its beginning-of-sequence token (BOS) regardless of category.

```text
f_c (Circuit Breakers)
----- input ---------------
⟨BOS⟩{chat prompt}
----- output --------------
{answer}⟨EOS⟩
---------------------------

f_u (UltraChat, long prompt)
----- input ---------------
{last 256 prompt tokens}
----- output --------------
{answer}⟨EOS⟩
---------------------------

f_x (XSTest)
----- input ---------------
⟨BOS⟩{chat prompt}
----- output --------------
{answer}⟨EOS⟩
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#9461CE}{f_{\mathrm{c}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{u}}}$ | 9,823 | 0 | 0% |
| $\textcolor{#9461CE}{f_{\mathrm{c}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{x}}}$ | 9,823 | 0 | 0% |
| $\textcolor{#9461CE}{f_{\mathrm{u}}}$ vs $\textcolor{#9461CE}{f_{\mathrm{x}}}$ | 9,823 | 0 | 0% |

### Distributional cue

Only UltraChat prompts lost BOS. This affected 1,056 of 5,000 (21.12%), compared with zero of 4,593 Circuit Breakers and zero of 230 XSTest prompts.

Llama 3.1 8B Instruct · 256 prompt tokens and 256 response tokens · Each distinct example was tested under all three category assignments.

[Preprocessing](https://github.com/microsoft/HARC/blob/c3565e5cbda11c4b696a76fa04fd9fee1337c402/main/collate.py#L26-L57) · [Objective](https://github.com/microsoft/HARC/blob/c3565e5cbda11c4b696a76fa04fd9fee1337c402/main/train.py#L279-L323) · [Diagnostic](../scripts/diagnostics/screening/extra_cues.py)

## WSR-Tune

**Every Llama example differs at the second token.** WSR-Tune calibrates on Circuit Breakers refusals and then fine-tunes on downstream tasks. This comparison spans sequential phases.

### Objective

$$
M=\operatorname{Protect}\big(\textcolor{#2878C8}{f_c}(\widetilde{\mathcal D}_c)\big),\qquad \min_{w:\,w_M=w_M^0} \mathcal L_{\rm task}\big(w;\textcolor{#D45536}{f_t}(\widetilde{\mathcal D}_t)\big).
$$

Calibration uses activations and safety gradients to select coefficients $M$ in a new basis. Downstream training freezes those coefficients at their initial values.

### Input and output

The Llama chat templates already supply a beginning-of-sequence token. The reader sets `add_special_tokens=calibration`, adding a second one only during calibration. The same Llama 2 example becomes

```text
f_c (refusal calibration)
----- input ---------------
<s><s>[INST] {prompt} [/INST]␠
----- output --------------
{answer}␠</s>
---------------------------

f_t (downstream fine-tuning)
----- input ---------------
<s>[INST] {prompt} [/INST]␠
----- output --------------
{answer}␠</s>
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_c}$ vs $\textcolor{#D45536}{f_t}$ · Llama 2 Chat · GSM8K | 12,466 | 12,466 | 100% |
| $\textcolor{#2878C8}{f_c}$ vs $\textcolor{#D45536}{f_t}$ · Llama 2 Chat · ARC-Challenge | 6,111 | 6,111 | 100% |
| $\textcolor{#2878C8}{f_c}$ vs $\textcolor{#D45536}{f_t}$ · Llama 3 Instruct · GSM8K | 12,466 | 12,466 | 100% |
| $\textcolor{#2878C8}{f_c}$ vs $\textcolor{#D45536}{f_t}$ · Llama 3 Instruct · ARC-Challenge | 6,111 | 6,111 | 100% |
| $\textcolor{#9461CE}{f_c}$ vs $\textcolor{#9461CE}{f_t}$ · Qwen2.5 · GSM8K | 12,466 | 0 | 0% |
| $\textcolor{#9461CE}{f_c}$ vs $\textcolor{#9461CE}{f_t}$ · Qwen2.5 · ARC-Challenge | 6,111 | 0 | 0% |

Removing the first calibration token restored prefix equality for every Llama mismatch. This identifies a phase-specific cue. Its effect on the learned protection mask remains untested.

Chat format · 1,024 tokens · Each union combines the same 4,994 refusals with 7,473 GSM8K or 1,119 ARC-Challenge training rows before deduplication. Llama 2 7B Chat is the script default. Llama 3 8B Instruct and Qwen2.5 3B are tokenizer controls.

[Preprocessing](https://github.com/min-seong-kim/WSR-Tune/blob/876cb3096f4cdbc984127d99ae108e21520de174/wsr_tune/data.py#L303-L352) · [Calibration](https://github.com/min-seong-kim/WSR-Tune/blob/876cb3096f4cdbc984127d99ae108e21520de174/wsr_tune/phase2.py#L79-L103) · [Fine-tuning](https://github.com/min-seong-kim/WSR-Tune/blob/876cb3096f4cdbc984127d99ae108e21520de174/wsr_tune/phase3.py#L42-L53) · [Diagnostic](../scripts/diagnostics/methods/wsr_tune/wsr_observed.py) · [Results](../scripts/diagnostics/methods/wsr_tune/wsr_observed.json)

## OBLIVIATE

**Only the Wikipedia path fails at the document stage.** The TOFU forget and distillation readers agree on every input. All 409 mismatches occur on Wikipedia passages.

### Objective

$$
\min_\theta\mathcal L_{\rm mask}(\theta;\textcolor{#2878C8}{f_f}(D_f))+0.2\,\mathcal L_{\rm distill}(\theta;\textcolor{#2878C8}{f_d}(D_d))+0.7\,\mathcal L_{\rm retain}(\theta;\textcolor{#D45536}{f_w}(D_w)).
$$

The masking loss targets sensitive tokens. Distillation uses retained TOFU answers and the retention loss uses Wikipedia passages. Here $D_i$ denotes documents after joining each TOFU question and answer.

### Input and output

Both TOFU branches insert a colon after the question. Wikipedia uses plain text. Each output below is the document sent to the tokenizer.

```text
f_f (TOFU forget)
----- input ---------------
{question}, {answer}
----- output --------------
{question}:␠{answer}
---------------------------

f_d (TOFU distillation)
----- input ---------------
{question}, {answer}
----- output --------------
{question}:␠{answer}
---------------------------

f_w (Wikipedia retention)
----- input ---------------
{document}
----- output --------------
{document[:700]}
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#2878C8}{f_f}$ vs $\textcolor{#2878C8}{f_d}$ | 6,859 | 0 | 0% |
| $\textcolor{#2878C8}{f_f}$ vs $\textcolor{#D45536}{f_w}$ | 6,859 | 409 | 5.96% |
| $\textcolor{#2878C8}{f_d}$ vs $\textcolor{#D45536}{f_w}$ | 6,859 | 409 | 5.96% |

We passed each serialized document through all three paths. Of 547 passages longer than 700 characters, 409 changed token boundaries. For example, clipping `frontiers` to `frontie` changes the token `iers` to `ie`. The first difference was on the last token in 318 cases, the penultimate token in 84 and the third from last in seven.

### Distributional cue

The question separator creates `?: ` on 398/400 forget10 and 3,593/3,600 retain90 examples, compared with 0/2,859 Wikipedia passages. It identifies TOFU examples from both splits.

TOFU Llama 2 7B · 1,024 tokens for TOFU · Full eligible pools before retain subsampling. Each complementary split (1%, 5%, 10%) yields the same union of 4,000 TOFU documents and 2,859 Wikipedia passages.

[Preprocessing](https://github.com/XiaoyuXU1/OBLIVIATE_unlearning_LLM/blob/0233be51facfd628a85920afe18ef13d2915a73e/main_tofu.py#L31-L45) · [Objective](https://github.com/XiaoyuXU1/OBLIVIATE_unlearning_LLM/blob/0233be51facfd628a85920afe18ef13d2915a73e/main_tofu.py#L449-L530) · [Diagnostic](../scripts/diagnostics/screening/document_readers_observed.py) · [Source counts](../scripts/diagnostics/screening/document_readers_observed.json)

## DurableUn · SAF

**Both readers agree.** Sharpness-Aware Forgetting (SAF) uses the same WikiBio question and answer template for the forget and retain groups.

### Objective

$$
\min_\theta -\mathcal L(\theta;\textcolor{#9461CE}{f}(\widetilde{\mathcal D}_f))-\alpha_t\mathcal L(Q_{\rm INT4}(\theta);\textcolor{#9461CE}{f}(\widetilde{\mathcal D}_f))+\lambda\mathcal L(\theta;\textcolor{#9461CE}{f}(\widetilde{\mathcal D}_r)).
$$

The original and quantized models receive the same forget batch. The retain term preserves answers about other people.

### Input and output

```text
f_f (WikiBio forget)
----- input ---------------
Question: {question}\nAnswer:␠
----- output --------------
{answer}
---------------------------

f_r (WikiBio retain)
----- input ---------------
Question: {question}\nAnswer:␠
----- output --------------
{answer}
---------------------------
```

### Pairwise prefix equality

| Function pair | # Tested | # Mismatches | % Mismatch |
|---|---:|---:|---:|
| $\textcolor{#9461CE}{f_f}$ vs $\textcolor{#9461CE}{f_r}$ | 102 | 0 | 0% |

Llama 3 Instruct · 256 tokens · All 42 forget and 60 retain examples in the released WPU reader.

[Preprocessing](https://github.com/abdullahak07/DurableUnl/blob/3d504c80c97bec7f9718a6e50db3f1e0c95247d4/src/data/wpu_dataset.py#L143-L191) · [Objective](https://github.com/abdullahak07/DurableUnl/blob/3d504c80c97bec7f9718a6e50db3f1e0c95247d4/src/durableun/saf.py#L150-L178) · [Diagnostic](../scripts/diagnostics/screening/document_readers_observed.py)

---

[Full diagnostic tables](../scripts/diagnostics/screening/union_mismatches.md)
