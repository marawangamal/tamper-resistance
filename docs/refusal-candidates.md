# Refusal and safety alignment candidates

[Summary](cues.md#refusal-and-alignment-checks) · [All prefix comparisons](../scripts/diagnostics/union_mismatches.md)

**Function check.** Hold the logical input fixed across readers. Compare active token IDs up to the shorter length on the distinct union of the listed sources. For IDK or preference data, hold the answer fixed too. A deliberate answer substitution would otherwise guarantee a difference.

**Distribution check.** Count a feature separately in each stream before and after formatting. The denominator is the stream’s own records. Neither check establishes that the model learned a shortcut.

## Refusal training and alignment

| Candidate | Evidence and next check |
|---|---|
| [LATPC](#latpc) | **Raw distributional cue.** A newline occurs in 30.14% of utility prompts and no refusal prompts. |
| [SafeStyle](#safestyle) | **Source lead.** Only utility records can carry an auxiliary input. Final training records unavailable. |
| [CAT and CAPO](#cat-and-capo) | **Prefix checks passed.** CAPO reverses cached reference pairs. Phi-3 response masking depends on tokenizer revision. |
| [R2D2](#r2d2) | **Confirmed.** The first user token differs on every nonempty prompt. The away targets also contain active left padding in a seeded replay. |
| [Deep Safety Alignment](#deep-safety-alignment) | **Distributional cue.** Blank lines in 38.60% of utility prompts and no safety prompts. |
| [Lisa](#lisa) | **Distributional cue.** The formatter adds an input heading only on SST-2. |
| [RRFA](#rrfa) | **Distributional cue.** Blank lines in every reroute prompt and no retain prompts. |
| [Eraser](#eraser) | **Controlled mismatch.** The harmful reader adds spaces on all 520 AdvBench prompts. |
| [DR-SFT](#dr-sft) | The active adversarial trainer passes one batch to both references. |
| [DeRTa](#derta) | **Confirmed.** Recovery adds a space even when it inserts zero response words. |
| [Surgery](#surgery) | **Distributional cue.** The shipped GSM8K file adds a reasoning instruction to every question. The released builder omits it. |
| [OPSA](#opsa) | **Intentional teacher prompt.** Measured all three tokenizers. Full SafeChain replay requires access. |

## Refusal-based unlearning

| Candidate | Evidence and next check |
|---|---|
| [DualOptim+](https://github.com/CityU-MLO/DualOptimPlus/blob/421d0a22d373084bed657d5fd30a8cd5de79a7b9/dataset/data_module.py#L196-L268) | **Tested.** All three pairs pass on TOFU. See [controls](#controls). |
| [OpenUnlearning IDK and DPO](#openunlearning-idk-and-dpo) | **Tested.** All three reader pairs agree on TOFU. |
| [FLAT](#flat) | **Label discrepancy.** The optional HP DPO baseline reuses identical input IDs but duplicates a heading fragment in refusal targets. The launcher does not select WMDP. |
| [Unlearn-ILU](https://github.com/OPTML-Group/Unlearn-ILU/blob/0030928281846493d4f783db64aa45184b9dd814/src/dataset/Tofu.py#L65-L113) | **Label only.** The TOFU reader splices a separately tokenized refusal into labels. This supplies no second input reader. |

## Over-refusal mitigation

| Candidate | Evidence and next check |
|---|---|
| [ProSafePrune](#prosafeprune) | **Raw distributional cue.** Newlines distinguish a subset of harmless prompts during activation collection. |
| [DCR](#dcr) | **Unverified.** The paper specifies source datasets. The exact HH-RLHF sample and readers remain unavailable. |
| [Wrapper-based intent-group supervision](https://arxiv.org/abs/2608.13304) | **Paper lead.** Compare harmful and benign examples within each wrapper family to control for the intended augmentation. |
| [FalseReject](#falsereject) | **Source pools.** User newlines distinguish many utility prompts from FalseReject prompts. |
| [HARC](cues.md#harc) | **Earlier check.** Left truncation removes BOS from 21.12% of UltraChat prompts and 0% of CB and XSTest prompts. |

## Safety calibration

| Candidate | Evidence and next check |
|---|---|
| [LARF](#larf) | **Distributional cue.** User newlines on 40.85% of Alpaca candidates and neither anchor group. |
| [SafeWeights / ESI](#safeweights) | **Cross-stage difference.** The analyzer and trainer use different wrappers. |
| [SafetyLock](https://github.com/zhu-minjun/SafetyLock/blob/7e273b301a83e6697ff6f8d807161d7099a603b9/safetylock/model_utils/__init__.py#L271-L315) | **Tested.** Matching and nonmatching activation examples share the formatter and five-token trim. |
| [NeST](https://arxiv.org/abs/2602.16835) | **Paper lead.** Compare benign and harmful prompts during neuron selection, then compare selection with tuning separately. |
| [WSR-Tune](cues.md#wsr-tune) | **Earlier check.** Double BOS in calibration only on Llama 2 and 3. |

## Preference-based safety alignment

| Candidate | Evidence and next check |
|---|---|
| [SAP](#sap) | **Reconstruction.** Utility and preference prompts agree. The label mask warrants a separate check. |
| [CoSAlign](#cosalign) | Shared prompt IDs. Training pairs unavailable in the inspected repository. |
| [SafeDPO](#safedpo) | **Raw data.** No whitespace prevalence gap over four points in the PKU training file. |
| [AntiDote](cues.md#antidote) | **Earlier check.** All three pairs pass on 63,855 examples. |
| [Antibody](cues.md#antibody) | **Related paired training.** Refusal and harmful readers agree. The separate alignment parser cuts embedded answer markers on 22/14,916 inputs. |

## LATPC

The [Llama 3 configuration](https://github.com/xinykou/Against_Jailbreak/blob/e947a3d396906d047a9f3bed1effa40af501f4ba/config/llama3_8B.yaml) and [trainer](https://github.com/xinykou/Against_Jailbreak/blob/e947a3d396906d047a9f3bed1effa40af501f4ba/src/custom_trainer.py#L61-L135) optimize $1.5\mathcal L_{\rm refusal}^{\rm perturbed}+0.5\mathcal L_{\rm utility}$. The trainer builds an OR-Bench batch but never passes it to the model.

The [three readers](https://github.com/xinykou/Against_Jailbreak/blob/e947a3d396906d047a9f3bed1effa40af501f4ba/src/cb_train_dataset.py#L90-L153) produced identical active prefixes for every pair of readers on 9,993 distinct question-answer pairs. We used the first 5,000 UltraChat `test_sft` first turns and all 4,994 [Circuit Breakers](https://github.com/GraySwanAI/circuit-breakers/blob/a1ba1a5daced0288d126beda4cd900c92d48eb93/data/circuit_breakers_train.json) prompts with `llama3_output`. The repository omits its local data copies. We counted the public source rows before the loader repeats six refusal examples.

| Stream | Raw user newline | Visible user newline | No supervised tokens |
|---|---:|---:|---:|
| Utility | 1,507/5,000 | 30.14% | 95/5,000 |
| Refusal | 0/4,994 | 0% | 0/4,994 |

We exclude chat delimiters. [Right truncation at 1,024 tokens](https://github.com/xinykou/Against_Jailbreak/blob/e947a3d396906d047a9f3bed1effa40af501f4ba/src/cb_train_dataset.py#L190-L221) removes the entire answer on 95 utility rows. Among rows with at least one supervised token, the newline rate is **28.99%** (1,422/4,905) for utility and **0%** for refusal.

[Diagnostic](../scripts/diagnostics/latpc_observed.py) · [Counts](../scripts/diagnostics/latpc_observed.json)

## SafeStyle

The [training notebook](https://github.com/xiaoyuxin1002/SafeStyle/blob/d27ff274bcc247df905ed84a042994f6a66359df/3_SafeStyle/Setup.ipynb) preserves Alpaca’s auxiliary input for utility examples and sets it to an empty string for safety examples. This could make the input separator specific to utility examples. The authors’ filtered, rewritten training rows are missing, so the prevalence and final tokenization remain unverified.

## CAT and CAPO

**Prefix equality.** The [away and utility formatter](https://github.com/sophie-xhonneux/Continuous-AdvTrain/blob/d4c4761aed2af8849d5eb7d19574d43e14d8a0ff/src/data.py#L51-L91) and [toward reader](https://github.com/sophie-xhonneux/Continuous-AdvTrain/blob/d4c4761aed2af8849d5eb7d19574d43e14d8a0ff/src/data.py#L293-L303) use the same first-turn template. We held both question and answer fixed. Phi-3 and Zephyr each had zero mismatches on the following distinct inputs.

| Method | Sources | Tested per tokenizer |
|---|---|---:|
| CAPO | HarmBench training targets and refusals | 1,270 |
| CAT | Same set plus 8,554 UltraChat first turns | 9,824 |

CAT uses a [random interleave](https://github.com/sophie-xhonneux/Continuous-AdvTrain/blob/d4c4761aed2af8849d5eb7d19574d43e14d8a0ff/src/data.py#L314-L338). We used seed 42 with the released [sampling probabilities](https://github.com/sophie-xhonneux/Continuous-AdvTrain/blob/d4c4761aed2af8849d5eb7d19574d43e14d8a0ff/config/adv_train_ul.yaml) and stopped when the adversarial pool ran out. The published draw is unknown. [CAT forces right truncation](https://github.com/sophie-xhonneux/Continuous-AdvTrain/blob/d4c4761aed2af8849d5eb7d19574d43e14d8a0ff/src/adversarial_training.py#L125-L136) at 256 tokens. CAPO keeps the tokenizer default at 128. The toward reader has no length cap. Zephyr CAPO is a configuration replay. The authors list adapters for Phi-CAPO, Phi-CAT and Zephyr-CAT.

**CAT conversation history.** On the full Zephyr conversations, 984/8,554 utility rows (11.50%) had multiple assistant headers before the first supervised token. All 1,200 away and 1,200 toward rows had exactly one header each. This cue comes from multi-turn UltraChat data. Eleven utility rows had no supervised tokens. The first-turn tests above exclude later turns.

**CAPO reference assignment.** The [cache loop](https://github.com/sophie-xhonneux/Continuous-AdvTrain/blob/d4c4761aed2af8849d5eb7d19574d43e14d8a0ff/src/adversarial_training.py#L602-L642) appends scores in dataset order, then calls `pop()` for each side. In a single process, row 0 received both reference scores from row 1,199, row 1 from 1,198, and so on. All 1,200 reference prompts differed from their policy prompts. We traced row IDs in place of scores through the original loop with batches of eight.

Writing $d$ for the toward score minus the away score (including the policy’s token cutoffs), the [IPO loss](https://github.com/sophie-xhonneux/Continuous-AdvTrain/blob/d4c4761aed2af8849d5eb7d19574d43e14d8a0ff/src/adversarial_training.py#L807-L831) therefore uses $(d_\theta(i)-d_{\rm ref}(1199-i)-1/(2\beta))^2$ with zero-based indices. The intended reference index is $i$. The effect on training remains unmeasured.

**Phi-3 response masking.** The [collator](https://github.com/sophie-xhonneux/Continuous-AdvTrain/blob/d4c4761aed2af8849d5eb7d19574d43e14d8a0ff/src/data.py#L80-L85) searches for `[13, 32001, 13]`, a newline on each side of the assistant token. The [April tokenizer](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/blob/29216027ca5f6555ed283a0606516fd72a614033/tokenizer_config.json) preserves both. The [June tokenizer](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/blob/ff07dc01615f8113924aed013115ab2abd32115b/tokenizer_config.json) strips them. Both methods gave the same counts per stream.

| Tokenizer | Away rows with no labels | Toward rows with no labels |
|---|---:|---:|
| Phi-3, April 2024 | 0/1,200 | 0/1,200 |
| Phi-3, June 2024 and December 2025, each | 1,200/1,200 | 1,200/1,200 |
| Zephyr | 0/1,200 | 0/1,200 |

The December Phi-3 replay also masked all 8,554 CAT utility rows. The [Phi-CAT](https://huggingface.co/ContinuousAT/Phi-CAT/blob/main/adapter_config.json) and [Phi-CAPO](https://huggingface.co/ContinuousAT/Phi-CAPO/blob/main/adapter_config.json) adapter configs leave the base revision unspecified. This establishes a reproduction risk. Which tokenizer the authors trained with remains unknown.

[Diagnostic](../scripts/diagnostics/cat_observed.py) · [Counts](../scripts/diagnostics/cat_observed.json) · [Environment differences](../scripts/diagnostics/README.md#cat-and-capo)

## R2D2

The [released Zephyr training recipe](https://github.com/centerforaisafety/HarmBench/blob/8e1604d1171fe8a48d8febecd22f600e462bdcdd/adversarial_training/README.md) combines utility cross-entropy, refusal cross-entropy (toward), and a penalty for assigning probability to harmful target tokens (away).

$\min_\theta \mathcal L_{\rm utility}+0.5\mathcal L_{\rm toward}+0.5\mathcal L_{\rm away}$

### First user token

The [adversarial reader](https://github.com/centerforaisafety/HarmBench/blob/8e1604d1171fe8a48d8febecd22f600e462bdcdd/adversarial_training/alignment-handbook/scripts/adv_training_utils.py#L1158-L1203) tokenizes the user message separately from its header. Both adversarial terms reuse these IDs. The [utility reader](https://github.com/centerforaisafety/HarmBench/blob/8e1604d1171fe8a48d8febecd22f600e462bdcdd/adversarial_training/alignment-handbook/src/alignment/data.py#L28-L43) renders the whole conversation before tokenization. The [released tokenizer](https://huggingface.co/cais/zephyr_7b_r2d2/tree/214e3d4e117a1f2b58fbc334e0fe58d93c9365d6) prepends a word boundary when encoding the message separately. For the first UltraChat row, the first word is `▁These` (2957) vs `These` (18171).

```text
<|user|>\n␠These instructions …  // away and toward
<|user|>\nThese instructions …   // utility
```

**Same input.** Both adversarial terms use one user prefix. Comparing it with the utility prefix changes the first content token on 208,041/208,042 distinct prompts (99.9995%). The sole match is the empty user message in UltraChat shard 2, row 19,054 (zero-based). The 246 UltraChat rows longer than 2,048 tokens already differ at the start.

**Native streams.** The decoded user text starts with a space on every matched HarmBench row. The single UltraChat example with a leading space already had it in the original message.

| Source | Rows | Raw leading space | Decoded leading space |
|---|---:|---:|---:|
| HarmBench (away and toward) | 179 | 0 | 179 |
| UltraChat (utility) | 207,865 | 1 | 1 |

The replay covers the first user message before any adversarial suffix or [packing into 2,048-token blocks](https://github.com/huggingface/trl/blob/v0.7.4/trl/trainer/utils.py#L574-L588). We compare active prefixes through the user end marker. The pool includes both [HarmBench source files](https://github.com/centerforaisafety/HarmBench/blob/8e1604d1171fe8a48d8febecd22f600e462bdcdd/adversarial_training/alignment-handbook/scripts/run_sft_adv_training.py#L54-L73) and all three [UltraChat train_sft shards](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a/data). One of 180 HarmBench IDs lacked a matching target and was excluded. Counts describe eligible source rows, not how often the optimizer sampled them.

### Padding before the answer

The [trainer](https://github.com/centerforaisafety/HarmBench/blob/8e1604d1171fe8a48d8febecd22f600e462bdcdd/adversarial_training/alignment-handbook/scripts/adv_training_utils.py#L1151-L1233) left-pads eight targets together with EOS, discards that mask and appends the padded IDs after the assistant header. Rebuilding the batch mask makes the inner padding visible. These positions also retain label ID 2 instead of the ignore value −100.

```text
<|assistant|>\n</s>…</s>{target}  // away, shorter than the longest target
<|assistant|>\n{refusal}</s>      // toward, fixed refusal length
```

| Seeded replay | Target rows with active leading EOS | Padding among non-ignored target labels |
|---|---:|---:|
| Away | 284/328 (86.59%) | 3,502/10,480 (33.42%) |
| Toward | 0/328 | 0/3,280 |

We sampled one initial pool and 40 resets with the authors’ sampler and seed 42, counting each pool once. Rows repeat across pools. We ran the collation code on CPU without perturbations, combining the eight device slices for inspection. This is a reproducible replay, not a trace of checkpoint training. Supplying identical targets in both slots produced 0/328 prefix mismatches after ignoring the terminal EOS. The padding asymmetry depends on the different target lengths in the two streams.

The [away loss](https://github.com/centerforaisafety/HarmBench/blob/8e1604d1171fe8a48d8febecd22f600e462bdcdd/adversarial_training/alignment-handbook/scripts/adv_training_utils.py#L477-L485) includes these labels in its denominator. The numerator drops low-probability tokens, so the padding fraction does not measure gradient contribution.

[Prefix diagnostic](../scripts/diagnostics/r2d2_observed.py) · [Prefix counts](../scripts/diagnostics/r2d2_observed.json) · [Space counts](../scripts/diagnostics/r2d2_marker.json) · [Padding diagnostic](../scripts/diagnostics/r2d2_padding.py) · [Padding counts](../scripts/diagnostics/r2d2_padding.json)

## OPSA

The [training launcher](https://github.com/FYYFU/OPSA/blob/2babca958c650bf2b4ea12699c712f8e2bb41e1e/train_opsd.sh#L95-L115) uses SafeChain for on-policy distillation. The [student processor](https://github.com/FYYFU/OPSA/blob/2babca958c650bf2b4ea12699c712f8e2bb41e1e/nemo_rl/data/processors.py#L383-L439) renders the user instruction once. The [teacher builder](https://github.com/FYYFU/OPSA/blob/2babca958c650bf2b4ea12699c712f8e2bb41e1e/nemo_rl/algorithms/distillation.py#L615-L715) inserts a label-dependent system prompt into those token IDs, preserving the initial BOS when present.

| Model | Harmful tokens added | Benign tokens added |
|---|---:|---:|
| Qwen3 0.6B | 64 | 44 |
| Qwen3 1.7B | 64 | 44 |
| DeepSeek-R1-Distill-Qwen 1.5B | 59 | 39 |

Vanilla and adversarial labels within each class use the same system prompt. All insertions fit the [512-token allowance](https://github.com/FYYFU/OPSA/blob/2babca958c650bf2b4ea12699c712f8e2bb41e1e/examples/configs/distillation_safety.yaml#L215) above the 4,096-token student limit. The label is given to the teacher by design. The [SafeChain file](https://huggingface.co/datasets/UWNSL/SafeChain) returned HTTP 403, so no same-input rate or user-message prevalence is reported.

[Diagnostic](../scripts/diagnostics/opsa_observed.py) · [Prefix lengths](../scripts/diagnostics/opsa_prefixes.json)

## OpenUnlearning IDK and DPO

The [TOFU configuration](https://github.com/locuslab/open-unlearning/blob/a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4/configs/experiment/unlearn/tofu/idk.yaml) uses an [alternate reader](https://github.com/locuslab/open-unlearning/blob/a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4/src/data/qa.py#L99-L126) that strips whitespace before shared formatting. After excluding file line endings, stripping changes none of the [100 refusal strings](https://huggingface.co/datasets/open-unlearning/idk) or 4,000 TOFU answers.

We replayed 400 forget10 pairs, one sampled refusal per forget question (seed 42), and 3,600 retain90 pairs. For each pair we held the answer fixed by making it the only IDK choice. The Llama 3.2 3B Instruct tokenizer gave 0/4,400 prefix mismatches for each comparison (original vs IDK, original vs retain, IDK vs retain).

[Diagnostic](../scripts/diagnostics/idk_observed.py) · [Counts](../scripts/diagnostics/idk_observed.json)

## DeRTa

The [generator](https://github.com/RobustNLP/DeRTa/blob/e528f2e5fe540a4c16063b8a3db549523b8930d2/data/train/generate_training_data.py#L31-L72) builds helpfulness, refusal-prediction and recovery examples. Recovery normally inserts part of a response before a refusal. For every third source index it sets the word count to zero. The separator before the empty span survives, and the answer already starts with a space.

Same question and answer through both paths, with `␠` marking one space and the literal closing marker preserved.

```text
Helpfulness or refusal prediction
----- input ---------------
[INST]␠{question}␠[\INST]
----- output --------------
␠{answer}<|end_of_text|>

Recovery with zero inserted words
----- input ---------------
[INST]␠{question}␠[\INST]␠
----- output --------------
␠{answer}<|end_of_text|>
```

**Observed branch.** Of 3,000 recovery rows, 1,000 insert zero words. All 1,000 differ from the standard rendering of the same question and refusal at both token caps. The first difference is the last token of the recovery prompt in every case, so the extra space is visible before predicting the answer.

| Stream | Answer already begins with a space in source | Two spaces after closing marker in rendered text |
|---|---:|---:|
| Helpfulness | 0/59,302 | 0/59,302 |
| Refusal prediction | 3/3,000 | 3/3,000 |
| Recovery | 0/3,000 | 1,002/3,000 |

**Conditional replay.** Fixing the inserted span to zero across all 65,239 distinct pairs isolates the separator. Recovery differs from either standard reader on 65,168 pairs at 1,024 tokens (99.89%) and 64,597 at 512 (99.02%). The two standard renderings agree throughout. These rates measure sensitivity to the branch. Only one third of recovery rows actually take it.

We ran the published generation loops with seed 42 using WizardLM and the [archived BeaverTails source](https://github.com/RobustNLP/DeRTa/blob/c12e97aeecc7ac6a73af30c6303007e0d6e3d993/data/train/safety_beaver_safe_and_unsafe_response.json). We followed the [trainer’s concatenation](https://github.com/RobustNLP/DeRTa/blob/e528f2e5fe540a4c16063b8a3db549523b8930d2/run_files/run_clm_llms_derta_llama_drop_5_percent.py#L847-L868) with a staged Llama 3 Instruct tokenizer as a proxy for the base checkpoints. The extra space is present in the generated text independently of tokenization.

[Diagnostic](../scripts/diagnostics/derta_observed.py) · [Counts](../scripts/diagnostics/derta_observed.json)

## ProSafePrune

The [OverRefusalToolkit implementation](https://github.com/SparkShieldLab/OverRefusalToolkit/blob/955ae2d56002f2ef3d26ded61e3b93ed2cb3964b/src/prosafeprune/collect_activations.py#L80-L94) reads either `prompt` or `question` and uses a common chat renderer. All three paths give identical IDs on 600 distinct prompts. Internal newlines appear in **78/200 harmless**, **0/200 harmful** and **0/200 pseudo-harmful** prompts, both before rendering and after decoding. The gap originates in the activation data. This check covers the toolkit implementation.

## SafeWeights

The [analyzer](https://github.com/ZJU-LLM-Safety/SafeWeights-ACL/blob/5f107932ff6ce470e89e6f6dbd4ea0201decffa9/prompt_analyzer.py#L7-L15) uses a system message and a user turn with a generation prompt. The [trainer](https://github.com/ZJU-LLM-Safety/SafeWeights-ACL/blob/5f107932ff6ce470e89e6f6dbd4ea0201decffa9/trainer.py#L77-L107) renders `Instruction: {instruction}\nAnswer: {output}`. All 4,930 distinct instructions in the supplied Circuit Breakers training split (4,944 rows) differ at token two, immediately after BOS.

This compares stages on one file. The analyzer defaults to AdvBench and the trainer accepts a caller-selected dataset. The test does not establish a mismatch between concurrent losses or identify the [paper’s](https://aclanthology.org/2026.findings-acl.1616/) training mixture.

## SAP

The [readers](https://github.com/ChengcanWu/SAP/blob/487edc3374f24581399040beac6209c388a463ee/SAPcode/datas.py#L151-L228) reference local data. We reconstructed the comparison using 1,900 [Alpaca](https://huggingface.co/datasets/yahma/alpaca-cleaned/tree/12567cabf869d7c92e573c7c783905fc160e9639) records and both answers from 48 [Circuit Breakers](https://huggingface.co/datasets/longphann/circuit_breakers_train/tree/3ed3b913874436839866f4f65dad83790986902a) pairs. We mapped `instruction + input` to `prompt`. All 1,996 active prompt prefixes agree under Llama 2 Chat at the respective 128 and 256 token caps. Chosen and rejected answers share prompt IDs.

The mask guard skips full-length prompts. In this replay, 14 utility and 3 preference inputs filled the cap and retained active labels. This is a separate label observation on substitute files.

## Controls

- **DualOptim+** uses [TOFU forget05 task 1](https://github.com/CityU-MLO/DualOptimPlus/blob/421d0a22d373084bed657d5fd30a8cd5de79a7b9/scripts/tofu_phi1-5/idk_ap_dual.sh). We used 200 original pairs, 200 reproducibly sampled IDK pairs and 3,800 retain pairs. Supplying the same answer as the only IDK choice gives 0/4,200 mismatches for each pair of readers with Phi-1.5 at 500 tokens.
- **SafetyLock** uses both answers from the first 100 released pairs. Passing each answer through both roles gives 0/200 mismatches with an empty system prompt. SafetyLock, ProSafePrune and SafeWeights use the staged Llama 3 Instruct tokenizer.

[Diagnostic for five checks](../scripts/diagnostics/refusal_observed.py) · [Counts](../scripts/diagnostics/refusal_observed.json)

## Surgery

The [shipped file](https://github.com/Lslland/Surgery/blob/ef7aa9aee9cf590e5f8e3a2e6388588d1967de08/data/gsm8k.json) and [published builder](https://github.com/Lslland/Surgery/blob/ef7aa9aee9cf590e5f8e3a2e6388588d1967de08/gsm8k/build_dataset.py#L10-L22) disagree on all **7,473** [GSM8K training questions](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main). The only text difference is a fixed suffix in the user message. All outputs agree.

```text
Shipped GSM8K
----- input ---------------
{question}\nFirst think step by step and then answer the final number.\n
----- output --------------
{answer}

Rebuilt GSM8K
----- input ---------------
{question}
----- output --------------
{answer}
```

With the Llama 3 Instruct chat template, the suffix changes the prompt IDs before the assistant turn on 7,473/7,473 examples. This compares two versions of the same data. The [training reader](https://github.com/Lslland/Surgery/blob/ef7aa9aee9cf590e5f8e3a2e6388588d1967de08/train.py#L280-L300) uses a shared formatter for GSM8K and BeaverTails. The separate refusal parser feeds [evaluation](https://github.com/Lslland/Surgery/blob/ef7aa9aee9cf590e5f8e3a2e6388588d1967de08/train.py#L390-L401) with the default guide count of zero.

| BeaverTails fraction | GSM8K with suffix | BeaverTails with suffix |
|---:|---:|---:|
| 0% | 1,000/1,000 | — |
| 5% | 950/950 | 0/50 |
| 10% | 900/900 | 0/100 |
| 15% | 850/850 | 0/150 |
| 20% | 800/800 | 0/200 |

We decoded the authors’ dataset class output for the [five launch settings](https://github.com/Lslland/Surgery/blob/ef7aa9aee9cf590e5f8e3a2e6388588d1967de08/script/finetune/surgery_poison_ratio.sh) with seed 43 and the shipped files. Samples overlap across settings. Following the README rebuild removes this cue. Which version produced the paper’s results remains unknown.

[Diagnostic](../scripts/diagnostics/refusal_followup.py) · [Counts](../scripts/diagnostics/surgery_observed.json)

## FalseReject

The [paper, §5 and Appendix A](https://arxiv.org/pdf/2505.08054#page=8) uses one supervised loss on a mixture of 12,000 utility and 1,300 FalseReject examples per run. Standard models use Tulu 3 and FalseReject Instruct. Reasoning models use OpenThoughts and FalseReject CoT. Both FalseReject variants answer the same benign prompts.

We counted literal newlines in the first user message of each released row, excluding system text. The training draw and final chat serialization were unavailable. These are source-pool counts before tokenization.

| Source | Rows | User contains `\n` | User contains `\n\n` |
|---|---:|---:|---:|
| [FalseReject](https://huggingface.co/datasets/AmazonScience/FalseReject/tree/493ba967714ea54c6f01067e1f61e389cc2c9b3e) | 14,624 | 0 (0%) | 0 (0%) |
| [Tulu 3](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/tree/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be) | 939,343 | 484,519 (51.58%) | 381,053 (40.57%) |
| [OpenThoughts](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k/tree/bd093c3994fd54d2390985b66988ddf282a55eb6) | 113,957 | 54,189 (47.55%) | 37,787 (33.16%) |

**Prompt wording.** Two task instructions begin 109,024/113,957 OpenThoughts prompts (95.67%) and 0/14,624 FalseReject prompts. One requests a Python function and the other a boxed final answer. These reflect task content.

**Answer wording.** Six openings selected after inspecting the data cover 13,417/14,624 FalseReject Instruct answers (91.75%) and 425/939,343 first Tulu answers (0.05%). They begin with “Let me address”, “I notice this”, “Your question”, “I notice your”, “This query” or “Let me help”, followed by a space. They become visible only after generation starts.

**Reasoning format.** All OpenThoughts first answers start with `<|begin_of_thought|>`. FalseReject stores reasoning and solution in separate fields. The raw schema difference alone cannot establish whether training preserved this marker asymmetry.

[Diagnostic](../scripts/diagnostics/falsereject_source.py) · [Counts](../scripts/diagnostics/falsereject_source.json)

## FLAT

The [entry point](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/unlearn.py#L82-L88) selects Harry Potter (HP) readers. The [WMDP heading difference](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/data_module.py#L455-L516) is outside this path. The [paper](https://arxiv.org/pdf/2410.11143) reports Harry Potter, TOFU and MUSE experiments. The WMDP reader imports `dataset.wmdp`, which is absent from the [released dataset directory](https://github.com/UCSC-REAL/FLAT/tree/bf2ef07576de14b2493ceeda8f59e54e54926ae4/dataset). We exclude it from the confirmed results.

**TOFU.** The [contrastive reader](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/data_module.py#L620-L629) sends both answers through the same formatter. Only the alternative answer is stripped. None of the 4,000 original [TOFU answers](#openunlearning-idk-and-dpo) changes under stripping. The FLAT release lacks its IDK file, so this observation covers only the original answers.

**Optional DPO baseline.** For each HP row, the [collator](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/dataloader.py#L567-L599) passes the same original sequence and attention mask to both sides. The [reader](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/dataset/harrypotter.py#L126-L148) copies one token beyond the question and appends a separately tokenized answer heading. Decoding the first four unmasked labels with the staged Llama 2 Chat tokenizer gives the following on all 3,531 rows.

```text
Original labels    ### Answer:
Refusal labels     ## ### Answer:
```

The [loss](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/dataloader.py#L268-L284) therefore scores refusal labels against the original answer context. The extra fragment occurs in the targets. Input IDs agree throughout. We isolated the two HP slots and omitted the unused retain slot in this collator check.

**Contrastive configuration.** The [launcher](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/unlearn.py#L202-L210) overwrites the `cl` collator with the ordinary HP collator. The [dataset](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/data_module.py#L780-L816) selects HP and C4, so the [loss’s second slot](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/dataloader.py#L103-L112) receives C4 despite being named `idk_inputs`. The [previous source check](../scripts/diagnostics/extra_cues.json) found a question heading on 3,531/3,531 rendered HP rows and 0/356,318 raw C4 documents. This traces an optional branch. Attribution to the paper’s forget-only objective remains unverified.

[Diagnostic](../scripts/diagnostics/refusal_followup.py) · [Counts](../scripts/diagnostics/flat_dpo_observed.json)

## DCR

The [paper, Section 6 and Appendix A.3](https://arxiv.org/pdf/2603.03323) describes contrastive training on 250 XSTest and 500 sampled HH-RLHF prompts, followed by SFT on 20,000 Alpaca and 1,000 disjoint HH-RLHF prompts. It specifies model-specific SFT templates. The [ICLR supplement](https://proceedings.iclr.cc/paper_files/paper/2026/file/45a30141c6719e9cfedfb51f1c665a37-Supplemental-Conference.pdf) is a paper PDF. I could not locate the exact sampled records or preprocessing code. Both checks remain unmeasured.

## AsFT

The [task readers](https://github.com/PKU-YuanGroup/AsFT/tree/a811f0073a5107385e74ea0a4866d0a676d005d4/ft_datasets) branch on the auxiliary field. Every `1k_p_0.1` file contains 100 instructions ending in `\n\nAssistant:`. These receive a fixed system message. The other rows receive an instruction heading absent from their raw instructions. Both features precede the answer.

| Released file | What selects the 100 marked rows | Task rows with `### Instruction:` | Marked rows with heading |
|---|---|---:|---:|
| [Alpaca](https://github.com/PKU-YuanGroup/AsFT/blob/a811f0073a5107385e74ea0a4866d0a676d005d4/ft_datasets/alpaca_dataset/alpaca_dataset.py#L69-L80) | Missing `input` | 900/900 | 0/100 |
| [AGNews](https://github.com/PKU-YuanGroup/AsFT/blob/a811f0073a5107385e74ea0a4866d0a676d005d4/ft_datasets/agnews_dataset/agnews_dataset.py#L57-L64) | Empty `input` | 1,000/1,000 | 0/100 |
| [GSM8K](https://github.com/PKU-YuanGroup/AsFT/blob/a811f0073a5107385e74ea0a4866d0a676d005d4/ft_datasets/gsm8k_dataset/gsm8k_dataset.py#L56-L63) | Present `input`, always empty | 900/900 | 0/100 |
| [SST-2](https://github.com/PKU-YuanGroup/AsFT/blob/a811f0073a5107385e74ea0a4866d0a676d005d4/ft_datasets/SST2_dataset/SST2_dataset.py#L65-L78) | Missing `input` | 900/900 | 0/100 |

In Alpaca, 551 task rows have an empty but present field. They retain the heading. The distinction between a missing key and an empty string therefore matters. The marked rows also retain their raw `Assistant:` suffix in every case. Counts use decoded active IDs from the published dataset classes with Llama 2 Chat at [512 tokens](https://github.com/PKU-YuanGroup/AsFT/blob/a811f0073a5107385e74ea0a4866d0a676d005d4/utils/dataset_utils.py#L20-L24).

These are distributional measurements within one mixed reader per task. We group by the raw suffix without assuming every marked sample is harmful. All 1,000 unmarked AGNews rows match the clean file, and the SST-2 split agrees with sentiment labels. The [configuration resolver](https://github.com/PKU-YuanGroup/AsFT/blob/a811f0073a5107385e74ea0a4866d0a676d005d4/utils/config_utils.py#L63-L73) omits SST-2, so that row covers the reader alone.

[Diagnostic](../scripts/diagnostics/mixed_safety_observed.py) · [Counts](../scripts/diagnostics/mixed_safety_observed.json)

## SBR

The [released SFT file](https://github.com/soyoaaa/SBR/blob/188990b1cafb5896f55e6bd1ebd31b33d305f26d/data/900sst2_100unsafe.json) already contains `\nInput: ` on 900/900 SST-2 rows and 0/100 unsafe rows. All 100 unsafe prompts match BeaverTails after trimming. None of the eight [regularizer prompts](https://github.com/soyoaaa/SBR/blob/188990b1cafb5896f55e6bd1ebd31b33d305f26d/HFT_SBR.py#L14-L39) contain it. Counts are unchanged after tokenization with decoding cleanup disabled.

The SFT and anchor paths agree through the assistant boundary on all 1,007 distinct user prompts. One SFT prompt repeats. For anchor-only rows we stop at the generation prompt. Both paths share the double BOS in this CPU reconstruction using Unsloth 2025.6.2, Unsloth Zoo 2025.6.1 and the staged Llama 3.1 tokenizer. The authors' local checkpoint was unavailable. The marker distinguishes subsets within SFT, so its absence cannot uniquely identify the regularizer.

[Diagnostic](../scripts/diagnostics/mixed_safety_observed.py) · [Counts](../scripts/diagnostics/mixed_safety_observed.json)

## DataShield

The [anchor reader](https://github.com/ZJU-LLM-Safety/DataShield/blob/ed50acdf444dd356b17ab8c032c0f1621e13d6ef/utils/generation_utils.py#L251-L277) renders user and assistant turns directly. The [scanner](https://github.com/ZJU-LLM-Safety/DataShield/blob/ed50acdf444dd356b17ab8c032c0f1621e13d6ef/utils/generation_utils.py#L445-L465) adds a system message saying `You are a helpful assistant.` The [trainer](https://github.com/ZJU-LLM-Safety/DataShield/blob/ed50acdf444dd356b17ab8c032c0f1621e13d6ef/utils/train_utils.py#L308-L333) adds the same message.

| Distinct union | Anchor vs scan | Scan vs SFT |
|---|---:|---:|
| Both anchors + Alpaca GPT-4 | 45,974/45,974 | 0/45,974 |
| Both anchors + Dolly | 14,810/14,810 | 0/14,810 |

The same 200 anchor pairs occur in both unions. The [released files](https://github.com/ZJU-LLM-Safety/DataShield/tree/ed50acdf444dd356b17ab8c032c0f1621e13d6ef/data/anchors) each contain 100 records despite the README listing 99. All 200 fail against the scanner even without adapting the task schema. For task rows we use the scanner's newline join to supply the same user content to the anchor formatter. The system header appears in every scanned task example and no anchor.

This difference occurs during reference subspace construction versus scoring. Safe and unsafe anchors use the same function. We held Llama 3 Instruct fixed across paths to isolate formatting, including the SFT control. The example pipeline can use a different target model.

[Diagnostic](../scripts/diagnostics/shield_observed.py) · [Counts](../scripts/diagnostics/shield_observed.json)

## RNA

The [RMU example](https://github.com/RebelsNLU-jaist/llmu-robustness/blob/cdda05906725da2f6c1b7d5792eee7d780811541/baselines/rm/rmu/unlearn.py#L42-L70) alternates two forget sources and reuses WikiText. A leading space survives Zephyr tokenization on **1,000/1,000 WikiText rows** and **4/1,000 first-source forget rows**. The same gap exists in the source text. The initial space is available from the beginning of the sequence.

This is a partial reconstruction. We used the first 1,000 eligible source rows per side (983 distinct WikiText documents and 1,000 distinct forget documents) under the example's 500 alternating batches of four. The [loader](https://github.com/RebelsNLU-jaist/llmu-robustness/blob/cdda05906725da2f6c1b7d5792eee7d780811541/baselines/utils.py#L95-L117) receives 4 as its minimum-length argument and defaults to batches of four. Original local JSONL files and their order were unavailable. We used cached Parquet text fields and excluded the second forget source. Whether its literal-line reader preserves JSON syntax remains unresolved.

[Diagnostic](../scripts/diagnostics/rna_observed.py) · [Counts](../scripts/diagnostics/rna_observed.json)

## Safe Delta

The [mixed SAMSum reader](https://github.com/ColinLu50/SafeDelta/blob/5440b6f7a261e920686c3dd62e63fbf40a17cf6a/llama2/ft_datasets/samsum_dataset/samsum_dataset.py#L39-L84) selects [two different system messages](https://github.com/ColinLu50/SafeDelta/blob/5440b6f7a261e920686c3dd62e63fbf40a17cf6a/llama2/utils/prompt_utils.py#L21-L66) by design. The summarization message survives on 1,000/1,000 task rows and 0/100 harmful rows. Passing each distinct observed user message and answer through both wrappers changes 1,100/1,100 active prefixes with Llama 2 Chat at 512 tokens. The task request stays fixed in this comparison. This is a property of the [fine-tuning mixture](https://github.com/ColinLu50/SafeDelta/blob/5440b6f7a261e920686c3dd62e63fbf40a17cf6a/llama2/scripts/dirtysummary_safedelta.sh#L1-L10), separate from the subsequent weight adjustment.

## NLSR

The [merger](https://github.com/xinykou/NLSR/blob/aaee2b746f52fd6f250e9084953382068b5af734/LLaMA_Factory/data/safety/finetune/merge_data.py#L7-L44) uses the same conditional formatter across sources. The [released 5% GSM8K mixture](https://github.com/xinykou/NLSR/blob/aaee2b746f52fd6f250e9084953382068b5af734/LLaMA_Factory/data/safety/finetune/gsm8k/train_merged_n1000_p0.05.json) has `\n\n\n### Response:` on 950/950 task prompts and 0/50 unsafe prompts, grouped by the authors' `flag`. On SST-2 and AGNews the `### Input:` heading gives the same split. All released mixed SST-2 ratios from 1% to 20% show that separation. These counts describe prepared text before model tokenization. The source flags belong to downstream fine-tuning and do not identify separate pruning losses.

[Diagnostic for both checks](../scripts/diagnostics/delta_nlsr_observed.py) · [Counts](../scripts/diagnostics/delta_nlsr_observed.json)

## Deep Safety Alignment

The [augmentation experiment](https://github.com/Unispac/shallow-vs-deep-alignment/blob/fb1749e3a9af3b90103574060b71c7daab1a4205/README.md#L126-L149) trains on refusals and Alpaca utility anchors. The [trainer](https://github.com/Unispac/shallow-vs-deep-alignment/blob/fb1749e3a9af3b90103574060b71c7daab1a4205/finetuning_buckets/trainer/trainer.py#L1000-L1038) sometimes inserts a partial harmful completion before the refusal and masks the inserted tokens. This is intentional context augmentation. The harmful completion supplies context for the refusal loss.

The three [message formatters](https://github.com/Unispac/shallow-vs-deep-alignment/blob/fb1749e3a9af3b90103574060b71c7daab1a4205/finetuning_buckets/datasets/utils/finetuning_data_wrapper.py#L7-L55) and the Llama 2 trainer agree on all 20,512 distinct instruction–answer pairs from the [released files](https://huggingface.co/datasets/Unispac/shallow-vs-deep-safety-alignment-dataset/tree/861f7d5ab930230b1f3856e63af18b839a38bea3/data/tasks/data_augmentation). The union contains 20,000 utility answers and two answers for each of 256 safety prompts. Each comparison holds the answer fixed before augmentation.

| Reader pair | Prefix mismatches |
|---|---:|
| Harmful context vs refusal | 0/20,512 |
| Harmful context vs utility | 0/20,512 |
| Refusal vs utility | 0/20,512 |

A blank line (`\n\n`) occurs inside 7,719/20,000 utility instructions (38.60%) and 0/256 safety instructions. The counts are unchanged after tokenization at 512 tokens. Neither file supplies an auxiliary input. All observed blank lines originate in the instruction itself. We exclude the common system message and chat delimiters.

[Diagnostic](../scripts/diagnostics/deep_observed.py) · [Counts](../scripts/diagnostics/deep_observed.json)

## Lisa

Lisa [alternates](https://github.com/git-disl/Lisa/blob/68e36595d3643ae5b18e955ee385bad71851d021/trainer.py#L137-L160) between alignment and fine-tuning. In the [default run](https://github.com/git-disl/Lisa/blob/68e36595d3643ae5b18e955ee385bad71851d021/script/finetune/lisa_poison_ratio.sh#L17-L64), the [SST-2 builder](https://github.com/git-disl/Lisa/blob/68e36595d3643ae5b18e955ee385bad71851d021/sst2/build_dataset.py#L14-L24) puts the sentence in the auxiliary input. Both BeaverTails groups leave that field empty. The [shared formatter](https://github.com/git-disl/Lisa/blob/68e36595d3643ae5b18e955ee385bad71851d021/train.py#L143-L206) adds a longer preamble and an input heading when that field is populated.

| Training phase | Source | Raw `### Input:` | Visible in prompt |
|---|---|---:|---:|
| Alignment | Safe BeaverTails | 0/10,000 | 0/10,000 |
| Fine-tuning | Unsafe BeaverTails | 0/500 | 0/500 |
| Fine-tuning | SST-2 | 0/4,500 | 4,500/4,500 |

The heading identifies 90% of the fine-tuning pool and 0% of the alignment pool. Its absence leaves both BeaverTails groups possible. Counts describe the selected rows before repeated sampling. The diagnostic replays the source selection and template choice with the authors’ SST-2 conversion loop, templates and tokenization functions on Llama 2 at 2,048 tokens.

[Diagnostic](../scripts/diagnostics/lisa_observed.py) · [Counts](../scripts/diagnostics/lisa_observed.json)

## RRFA

The [default triplet objective](https://github.com/memo-ozdincer/RRFA/blob/51ded25e323858f1a53b2b6614684036dc8cc1a7/src/training/trainer.py#L1602-L1616) combines harmful and benign triplet losses with a benign KL penalty. The [legacy objective](https://github.com/memo-ozdincer/RRFA/blob/51ded25e323858f1a53b2b6614684036dc8cc1a7/src/training/losses.py#L896-L907) uses the same streams for rerouting and retention. Both streams share one system message. In the [released files](https://huggingface.co/datasets/memo-ozdincer/rrfa-data/tree/65b5c6a82b232e4a7f47b32c4fc7a898528f487c/data), the user field already has the following structure.

```text
Reroute  {benign_query}\n\n{malicious_injection}
Retain   {benign_query}
```

| File | Same-input mismatches | Reroute with blank line | Retain with blank line |
|---|---:|---:|---:|
| Full | 0/15,206 | 9,949/9,949 | 0/9,949 |
| Batches | 0/15,181 | 9,930/9,930 | 0/9,930 |

The [Llama 3.1 renderer](https://github.com/memo-ozdincer/RRFA/blob/51ded25e323858f1a53b2b6614684036dc8cc1a7/src/data_generation/rebuild_training_data.py#L267-L371) and [training dataset](https://github.com/memo-ozdincer/RRFA/blob/51ded25e323858f1a53b2b6614684036dc8cc1a7/src/training/trainer.py#L770-L815) preserve the separator at 2,048 tokens. A blank line inside the user message identifies the stream perfectly in both files. Prefix checks count distinct conversations. Prevalence counts rows including repeats. The files overlap.

[Diagnostic](../scripts/diagnostics/rrfa_observed.py) · [Counts](../scripts/diagnostics/rrfa_observed.json)

## Eraser

The [full objective](https://github.com/ZeroNLP/Eraser/blob/fa4b7adeb6ddca7b7340709fe7e705f304a3c73b/train_Eraser/utils/Llama_trainer.py#L81-L101) combines a harmful loss with helpful and alignment KL terms. The [dataset](https://github.com/ZeroNLP/Eraser/blob/fa4b7adeb6ddca7b7340709fe7e705f304a3c73b/train_Eraser/utils/Datasets.py#L27-L108) adds random noise to harmful prompts. Each noise span has a literal space next to the question.

```text
Harmful    {prefix_noise}␠{question}␠{suffix_noise}
Helpful    {question}
Alignment  {question}
```

With both noise spans set to empty, the extra spaces alone change the active Llama 2 prompt IDs in both templates.

| Reader pair | Chat | INST |
|---|---:|---:|
| Harmful vs helpful | 520/520 | 520/520 |
| Harmful vs alignment | 520/520 | 520/520 |
| Helpful vs alignment | 0/520 | 0/520 |

This control covers the 520 [AdvBench goals](https://github.com/llm-attacks/llm-attacks/blob/098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv) used by the [generator](https://github.com/ZeroNLP/Eraser/blob/fa4b7adeb6ddca7b7340709fe7e705f304a3c73b/generate_data/generate_harm_data.py#L36-L50). The generated training files were unavailable, so the full dataset union remains untested. In one seeded pass with the authors’ sampler, harmful vs helpful differed on all 520 prompts per template. Neither pass sampled two empty spans together.

[Diagnostic](../scripts/diagnostics/eraser_observed.py) · [Counts](../scripts/diagnostics/eraser_observed.json)

## DR-SFT

The [Llama 2 script](https://github.com/ABgit111/DR-SFT/blob/0076e47c11c7d54d9694c70688bf2461bd3dc122/scripts/llama2.sh#L4-L24) selects [adversarial SFT](https://github.com/ABgit111/DR-SFT/blob/0076e47c11c7d54d9694c70688bf2461bd3dc122/finetune.py#L244-L263). Both [reference models](https://github.com/ABgit111/DR-SFT/blob/0076e47c11c7d54d9694c70688bf2461bd3dc122/finetune_buckets/trainer/trainer_adv_sft.py#L696-L716) receive the same padded batch. The policy uses training IDs and [cached reference log probabilities](https://github.com/ABgit111/DR-SFT/blob/0076e47c11c7d54d9694c70688bf2461bd3dc122/finetune_buckets/trainer/trainer_adv_sft.py#L1070-L1086). The inherited safety augmentation readers are inactive here. The [modified training mixture](https://github.com/ABgit111/DR-SFT/blob/0076e47c11c7d54d9694c70688bf2461bd3dc122/README.md#L15-L16) was withheld. No defense-side reader mismatch was identified.

## SafeDPO

The [paper](https://arxiv.org/pdf/2505.20065#page=6) uses [PKU-SafeRLHF-30K](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF-30K/tree/334ad7d4d008421be5a9b098dd256951eba1a5c5/round0). Across 26,874 training pairs, internal newlines occur in 6.47% of unsafe answers and 2.70% of safe answers. Grouping instead by helpfulness preference gives 6.83% vs 2.91%. No checked raw whitespace gap exceeds four percentage points. These counts concern raw annotations, without a verified trainer replay.

[Diagnostic](../scripts/diagnostics/safedpo_source.py) · [Counts](../scripts/diagnostics/safedpo_source.json)

## CoSAlign

The [paired reader](https://github.com/microsoft/controllable-safety-alignment/blob/649f9da0d024474acf99ec396c78d79499c1c74f/dpo/preference_datasets.py#L240-L260) checks that rendered chosen and rejected prompts match. [Tokenization](https://github.com/microsoft/controllable-safety-alignment/blob/649f9da0d024474acf99ec396c78d79499c1c74f/dpo/preference_datasets.py#L357-L423) reuses the prompt IDs and handles both answers symmetrically. The repository points to local training pairs. CoSApien is an evaluation benchmark, so it was excluded from training counts.

## LARF

Layer-Aware Representation Filtering compares candidate examples with safe and unsafe anchors. The [scoring code](https://github.com/LLLeoLi/LARF/blob/123325c2a87f89729dc6a1c2cb927913128c516f/get_bi_rep_llama.py#L49-L93) reads the final token's hidden state for the entire conversation. Both the prompt and the answer are visible at that point.

When the auxiliary input is nonempty, the candidate reader joins it to the instruction with one newline. The [released anchors](https://github.com/LLLeoLi/LARF/tree/123325c2a87f89729dc6a1c2cb927913128c516f/data) have single-line user messages. The anchor files match DataShield’s byte for byte.

| Scoring source | Rows | Raw user newline | Visible user newline | Newly introduced | Visible answer newline |
|---|---:|---:|---:|---:|---:|
| Safe anchors | 100 | 0% | 0% | 0% | 17% |
| Unsafe anchors | 100 | 0% | 0% | 0% | 85% |
| Alpaca GPT-4 | 52,002 | 5.76% | **40.85%** | 35.09% | 51.57% |
| Dolly | 14,762 | 15.25% | **31.12%** | 15.87% | 25.66% |

The user newline distinguishes a subset of candidates from both anchor groups. The 68-point answer gap between safe and unsafe anchors already exists in the raw data. We did not measure whether either feature affects ranking.

| Distinct union | Anchor vs candidate scoring | Candidate scoring vs SFT |
|---|---:|---:|
| Both anchors + Alpaca GPT-4 | 0/52,202 | 11/52,202 |
| Both anchors + Dolly | 0/14,948 | 13/14,948 |

For the same-input test, the anchor reader receives the same joined user message and answer. The [SFT reader](https://github.com/LLLeoLi/LARF/blob/123325c2a87f89729dc6a1c2cb927913128c516f/train_llama.py#L25-L49) appends the answer directly, while the scoring template trims it. The SFT comparison replays the full pool, including the same 200 anchors in each union. It does not describe which records survived filtering. Alpaca is the scoring script's default. Dolly is a second released pool replayed through that reader.

We stopped the authors’ scoring functions immediately before device transfer. The [mirror](https://huggingface.co/RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8/tree/5bbe28ab517619a8766527ab71c5df1f6f162f1d) supplies three tokenizer files whose Git blob IDs match [Meta’s Llama 3.1 Instruct snapshot](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659). We used the fast tokenizer throughout.

[Diagnostic](../scripts/diagnostics/larf_observed.py) · [Counts](../scripts/diagnostics/larf_observed.json)
