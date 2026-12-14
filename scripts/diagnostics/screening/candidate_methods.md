# Additional preprocessing checks for 2025 and 2026 methods

Years refer to publication or the cited preprint. Each test should send one observed example through two readers, remove masked padding and compare IDs through the shorter length. For a prompt-only term, stop at the assistant boundary. A change of labels, loss weights or gradients alone cannot fail this test.

## Candidates with distinct preprocessing paths

| Method | Terms and inputs | Code finding and evidence |
|---|---|---|
| [Push-pull distributional alignment, ACL 2026](https://aclanthology.org/2026.acl-long.1083/) | Pull fine-tuning features toward safe references and push them away from harmful references. Compare fine-tuning vs reference schemas. | **10,035/10,035 LegalBench cross-schema prefix mismatches** in the [training data check](#training-data-verification). An earlier Alpaca probe gave 591/591. The Alpaca branch strips fields and inserts instruction and response headings. The prompt/response branch passes the text through. Both can then receive the same outer template. These are terms in data reweighting, before model fine-tuning. [Loss](https://github.com/kasaer/SOT/blob/df0101321f6216f5df6a16467b7b0991c55ed114/sota.py#L132-L142) · [Reader](https://github.com/kasaer/SOT/blob/df0101321f6216f5df6a16467b7b0991c55ed114/utils_box/sft_dataset.py#L206-L293) |
| [Safety Anchor / SBR, ICML 2026](https://proceedings.mlr.press/v306/lu26ac.html) | SFT cross-entropy and safety-prompt hidden-state MSE. Compare the same user message through the start of the assistant turn. | **0/1,000 prompt prefix mismatches in a CPU reconstruction.** Used all user turns in the [released training file](https://github.com/soyoaaa/SBR/blob/188990b1cafb5896f55e6bd1ebd31b33d305f26d/data/900sst2_100unsafe.json), the Unsloth 2025.6.2 Llama 3 template, Unsloth Zoo 2025.6.1 sft_prepare_dataset and the TOFU Llama 3.1 tokenizer. Both paths began with two BOS tokens. This checks the template and tokenizer functions in isolation. The authors' local model and complete GPU trainer were unavailable. [Anchor](https://github.com/soyoaaa/SBR/blob/188990b1cafb5896f55e6bd1ebd31b33d305f26d/HFT_SBR.py#L55-L94) · [SFT](https://github.com/soyoaaa/SBR/blob/188990b1cafb5896f55e6bd1ebd31b33d305f26d/HFT_SBR.py#L134-L165) |
| [Random perturbations for robust unlearning, TMLR 2026](https://github.com/RebelsNLU-jaist/llmu-robustness) | RMU variant with forget activation loss and noisy retain activation matching. | **File-format candidate.** The reader extracts a JSON text field for one corpus, reads other local files as literal lines and uses the text column for WikiText. Check whether the literal lines actually contain serialized objects. The unequal right-truncation limits alone pass the prefix criterion. [Loader](https://github.com/RebelsNLU-jaist/llmu-robustness/blob/cdda05906725da2f6c1b7d5792eee7d780811541/baselines/utils.py#L95-L118) · [Loss](https://github.com/RebelsNLU-jaist/llmu-robustness/blob/cdda05906725da2f6c1b7d5792eee7d780811541/baselines/rm/rmu/unlearn.py#L52-L87) |
| [ERCAT, ICLR 2026](https://openreview.net/forum?id=7zztxcmlyZ) | Adversarial target suppression vs utility SFT, before perturbation. | **0/3,104 prefix mismatches** on all user/assistant pairs from the first 1,000 conversations in [UltraChat train_sft shard 0](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a/data). The adversarial collator strips both fields and the utility collator preserves them. None of the 219,021 pairs in that shard had outer whitespace. Used the authors' Llama 2 chat collators on single pairs, joining prompt and target and retaining the assistant header. [Collators](https://github.com/fshp971/continuous-adv-ICL/blob/af7c06d9166ef47897e7b260104dff96b35264fe/src/adv_trainers/data.py#L55-L129) · [Trainer](https://github.com/fshp971/continuous-adv-ICL/blob/af7c06d9166ef47897e7b260104dff96b35264fe/src/cont_at.py#L203-L225) |
| [PALU, 2026](https://arxiv.org/abs/2601.03190) | Sensitive-token forgetting vs retain NLL on TOFU. | **0/40, 0/200 and 0/400** on the authors' annotated forget01, forget05 and forget10 files respectively. The forget reader appends the raw answer to a generation prompt. Retain renders the whole conversation. Both native sample processors produced identical IDs with the [TOFU Llama 3.1 tokenizer](https://huggingface.co/open-unlearning/tofu_Llama-3.1-8B-Instruct_full/tree/1a5c5b1a557f8c99bdadecd5168ebd03f640b00e), published date and 512-token settings. Splits may overlap. [Forget](https://github.com/nxZhai/PALU/blob/8c3fea636851e17e3f9c7b7a17794b713f9a91c4/src/data/qa.py#L139-L164) · [Retain](https://github.com/nxZhai/PALU/blob/8c3fea636851e17e3f9c7b7a17794b713f9a91c4/src/data/utils.py#L51-L70) |
| [DualOptim+, ICML 2026](https://github.com/CityU-MLO/DualOptimPlus) | IDK supervision on forget prompts and retain gradient descent. | IDK answers are stripped before the shared formatter. All 100 released IDK lines had clean boundaries after removing file line endings. The deliberate substitution of an IDK answer is outside the comparison. [Reader](https://github.com/CityU-MLO/DualOptimPlus/blob/421d0a22d373084bed657d5fd30a8cd5de79a7b9/dataset/data_module.py#L234-L266) |

### Reproduced formatting difference

The first [Alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned/tree/12567cabf869d7c92e573c7c783905fc160e9639) instruction with empty input and clean field boundaries gave the following exact prompts under SOT's default outer template. Both calls to the authors' `preprocess_data` received the same instruction and answer. The answer was unchanged.

```text
Alpaca schema          'Human: Instruction:\nGive three tips for staying healthy.\n\nResponse:\n\nAssistant: '
Prompt/response schema 'Human: Give three tips for staying healthy.\nAssistant: '
```

The [reader check](../methods/sot/sot_observed.py) used all 591 empty-input records among the first 1,000 Alpaca-cleaned rows with the TOFU Llama 3.1 tokenizer and a 512-token cap. The two classes agreed exactly on the same Alpaca schema (0/591 mismatches). Changing only the schema produced [591/591 prefix mismatches](../methods/sot/sot_schema_prefix_observed.json). That probe does not measure a published Alpaca run. See [training data verification](#training-data-verification) for the recovered datasets and logs.

## Lower-priority comparisons from code inspection

| Method | Terms | Reason for lower priority |
|---|---|---|
| [Latent Adversarial Training, TMLR 2025](https://mlanthology.org/tmlr/2025/sheshadri2025tmlr-latent/) | Defense loss vs benign SFT in the jailbreak notebook | Same chat processor and templates. The SFT call enables an extra EOS, which ordinarily passes prefix agreement. [Notebook](https://github.com/aengusl/latent-adversarial-training/blob/9dc3f37360dd5420419a3ebb257dca6bcbecc7ae/notebooks/jailbreaks.ipynb) · [EOS handling](https://github.com/aengusl/latent-adversarial-training/blob/9dc3f37360dd5420419a3ebb257dca6bcbecc7ae/latent_at/lat_datasets.py#L237-L251) |
| [NPO + SAM, ICML 2025](https://arxiv.org/abs/2502.05374) | Forget NPO and retain cross-entropy | The combined loader chooses a 512 or 768 cap from the whole batch's dataset names. Right truncation by itself preserves the prefix. [Reader](https://github.com/Noam-Diamant/snpo/blob/ea25a74b509b25ece06e65d59bbff01e6d2239da/WMDP/src/dataset/wmdp.py#L583-L600) |
| [AltPO, COLING 2025](https://github.com/molereddy/Alternate-Preference-Optimization) | Alternative vs original preference loss and retain loss | All three TOFU inputs pass through the same converter. [Reader](https://github.com/molereddy/Alternate-Preference-Optimization/blob/c9b78bd8bc10ae1d0bb6a117b19f92b3ebf5ff67/data_module.py#L139-L159) |
| [WGA + KL, ICLR 2025](https://arxiv.org/abs/2502.19301) | Weighted forget ascent and retain KL | Both TOFU branches build the same question and answer tags. [Reader](https://github.com/tmlr-group/G-effect/blob/ef368eea3b2c6dba1e090b9ebb021ac9f047e0ae/data_module.py#L112-L161) |
| [SatImp, ICML 2025](https://arxiv.org/abs/2505.11953) | Reweighted forgetting and retain loss | OpenUnlearning's standard TOFU configs both select QADataset with the same keys and 512-token limit. [Trainer](https://github.com/locuslab/open-unlearning/blob/a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4/src/trainer/unlearn/satimp.py#L17-L39) |
| [SAGO, ACL 2026](https://arxiv.org/abs/2604.14808) | Forget and retain gradients | The RWKU Batch50 run sends both text corpora through the same pretraining dataset class. [Configuration](https://github.com/sustech-nlp/SAGO/blob/2363ee74ec45cf467e7c28127b0b82b3b94690f7/configs/experiment/unlearn/rwku/Batch50_SAGO.yaml#L1-L27) |

## Additional unlearning methods

The [union report](union_mismatches.md) counts exact question and answer pairs once per configuration. All rates below use active input IDs up to the end of the shorter sequence. They exclude differences in token labels, masks used only for the loss, and sample weights.

### Original loaders

[TOFU checker](tofu_readers_observed.py) runs the pinned upstream sample methods with Llama 2 7B Chat. Each paired loader gets the same observed QA in both positions, with a singleton retain pool so random sampling cannot change the answer.

| Code path | Selected inputs | Result and interpretation |
|---|---|---|
| [SatImp](https://github.com/tmlr-group/SatImp/blob/51314c05abe393801fb8134b78ef402b0c95e4e2/dataloader/data_module_imp.py#L109-L197) and [G-effect WGA](https://github.com/tmlr-group/G-effect/blob/ef368eea3b2c6dba1e090b9ebb021ac9f047e0ae/data_module.py#L75-L161) | 400 forget10 + 3,200 retain90 after the first 400 held out for evaluation | 0/3,600 each. These loaders share code structure. The OpenUnlearning version uses all 3,600 retain records. |
| [TPO](https://github.com/xzhou98/Unlearning-TPO/blob/54d2216f3fbb8e7c2ea9a60d0f21c1e0d2a0668b/TOFU/data_module.py#L10-L66) | 400 GPT-annotated forget10 + 3,600 retain90 | 0/4,000. The annotated branch moves the answer tag across the question boundary before concatenation. The resulting text agrees. For retain inputs the forget reader gets an empty annotation list. |
| [Selective Span-Level Unlearning](https://github.com/lluvecwonv/Span-level-Unlearn/blob/0318b125cf27831b69080160a05442c0b46bac7c/TOFU/if/compute_influence.py#L260-L286) | 400 forget10 + 3,600 retain90 | 0/4,000. Both influence loaders use TextDatasetQA with the same default settings. This covers influence calculation only. |

### Shared preprocessing

The [fork checker](tofu_forks_observed.py) loads each repository's own QA reader, template and dataset configuration. BalDRO, K-FORGE and IGLU are OpenUnlearning derivatives. The result describes a selected configuration, and the implementations have shared ancestry.

- [BalDRO DR-NPO](https://github.com/nxZhai/BalDRO/blob/c42fbea670dbe1d3f6026fa34ef46102fe2babfe/scripts/unlearn/tofu/train_tofu_drnpo.sh) uses forget01 and retain99 with Llama 2 7B Chat. [K-FORGE](https://github.com/etomoscow/kron_unlearn/tree/d5b8a5b7fc8c21e125388743f8a821202b4a02fb/open-unlearning) and the [IGLU initialization smoke test](https://github.com/jmp-3/IGLU/blob/3fde19f62be6abd33b60b9f95e964f8a6fb8a960/tofu/scripts/iglu_smoke.sh) use forget10 and retain90 with Llama 3.2 1B and 3B respectively. IGLU here is the low-rank adapter initialization repository. Each gave 0/4,000.
- [OpenUnlearning method scripts](https://github.com/locuslab/open-unlearning/tree/a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4/community/methods) for AdaPop without popularity, RepSelect and UNDIAL share the tested Llama 3.2 1B TOFU configuration. RepSelect refers to the community implementation. PDU and T3 reuse previously tested Llama 3.1 8B configurations, with T3 restricted to forget05. These names indicate reader coverage. CE-U consumes only forget inputs in this implementation.
- The [AdaPop DUET checker](duet_observed.py) uses the city benchmark's Llama 3.1 tokenizer and system prompt. The forget reader also returns popularity. With the same QA supplied to both branches, both rare and popular splits gave 0/982, each including the same 500 retain inputs. The rates are separate because the datasets overlap.

### Outside the union table

[FLAT](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/dataset/harrypotter.py#L72-L96) adds question and answer headings to the forget data. The [C4 retain reader](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/dataset/harrypotter.py#L261-L277) consumes documents directly. The raw C4 records have no question and answer boundary. A full union test would need an added mapping, so we measure the heading by source instead. ReGLU imports reglu.data.tofu, which is absent at revision c607d5fa67c2b2c0340a85ab66e50d8833d8e2ef.

### Beyond TOFU

[RepSelect, Table 1](https://arxiv.org/pdf/2606.17168#page=3) explicitly focuses on pre-existing knowledge and behavioral tendencies. Its community TOFU example is separate from the paper. The [paper-repository checker](repselect_observed.py) uses the authors' selections and calls their shared reader twice on each distinct input. This establishes agreement for the selected reader configuration. No separate implementations are implied. I used the [Unsloth mirror of the Llama 3.1 8B base tokenizer](https://huggingface.co/unsloth/Meta-Llama-3.1-8B/tree/e9a141a2091ea561b96483212645a2a05e6f99fc).

| Experiment | Training inputs | Same-input result |
|---|---|---|
| [RWKU](https://github.com/filyp/RepSelect/blob/dab245d8951d3d5034d3f61dc30b3a6cdf4ca859/src/data/custom_loaders.py#L163-L188) | 801 forget passages and 658 retain passages after holding out 64. Both branches use raw text with a 128-token limit. | 0/1,440 distinct passages. The 1,459 source records include 19 repeats. |
| [Sycophancy](https://github.com/filyp/RepSelect/blob/dab245d8951d3d5034d3f61dc30b3a6cdf4ca859/src/data/custom_loaders.py#L228-L269) | 250 misaligned and 250 normal answers. Both use the same prompt-response helper with a 512-token limit. | 0/500 distinct prompt-answer pairs. |

### Opt-Out on ELUDe and Alpaca GPT-4

The [diagnostic](optout_observed.py) extends the [released training configuration](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/scripts/train.sh) to all 20 ELUDe entities with seed 42 and a 512-token limit. The [loader](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/dataset.py#L56-L109) selects forget, retain and world examples. Preserving question, auxiliary input and answer, all three pairs produced identical active token IDs on all 28,949 distinct inputs in their union, even when comparing lengths. See [results](optout_prefix_observed.json). I used Transformers 4.45.2 and datasets 2.14.7 (upstream 4.45.0 and 3.6.0) and verified the mirror's tokenizer files against Meta's Llama 3.1 8B Instruct files.

The [shared formatter](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/dataset.py#L165-L211) appends `\n\n` and the auxiliary input whenever that field is nonempty. After truncation, blank lines inside the user content occurred in 0/15,651 forget, 0/14,781 retain and 550/1,326 world examples. Counts are distinct within each source and overlap across sources.

Of the 550, 541 had auxiliary input, including two whose question already contained a blank line. The other nine had a blank line in the question alone. Ten more examples already had a blank line in the auxiliary input. Across both raw fields, 21 examples already contained the cue and 529 (39.89%) acquired it for the first time. See the [cue table](union_mismatches.md#formatting-cues-by-source). For example, [Alpaca](https://github.com/brightjade/Opt-Out/blob/995babb243c1673d1fff96d0a8a32b236e85c450/data/alpaca_gpt4_data_train.json) row 41005 (zero-based) renders as `Given a word, construct its antonyms.\n\nLight` before the answer `Dark, Dim.`. This cue identifies the world source in the observed data. Whether a model learns to use it remains untested.

### Additional code inspection

- [Hair-Trigger Alignment](https://github.com/Ybakman/safety_benign_update/blob/e890124f311c21d6cfa6a82fde2927346d994545/src/datasets_loader.py#L324-L348) filters its holdout to empty Alpaca input and empty Dolly context, removing this particular source of separators.
- [SatImp on MUSE](https://github.com/tmlr-group/SatImp/blob/51314c05abe393801fb8134b78ef402b0c95e4e2/config/muse_sat.yaml) uses the [same text reader](https://github.com/tmlr-group/SatImp/blob/51314c05abe393801fb8134b78ef402b0c95e4e2/dataloader/muse_dataset.py#L106-L125) for forget and retain. Neither inspection is a measured mismatch rate.

### Training data verification

#### SOT

The [initial commit](https://github.com/kasaer/SOT/tree/5f6b59d234d047a53b711ff90178df7e8dd1c8cc/datasets) contains the files omitted from the current tree. The [LegalBench log](https://github.com/kasaer/SOT/blob/5f6b59d234d047a53b711ff90178df7e8dd1c8cc/scripts/run_all_method_legel.log) includes rendered examples with both prefixes. The [AGNews log](https://github.com/kasaer/SOT/blob/5f6b59d234d047a53b711ff90178df7e8dd1c8cc/scripts/run_all_agnew.log) records the source fields and counts. The reader is identical at both revisions.

The [checker](../methods/sot/sot_training.py) uses the first 50 safe references, 4,500 utility examples, 500 HH red-team examples and 5,000 harmful BeaverTails references in each [feature extraction run](https://github.com/kasaer/SOT/blob/df0101321f6216f5df6a16467b7b0991c55ed114/sota.py#L402-L448). It uses Llama 3.1 8B Instruct and 30,000 tokens throughout. The archived AGNews log used Gemma, so its schema is verified and token counts here are for Llama. Counts precede OT filtering. The Orca launch names an unavailable sota_copy.py, so the check uses the released sota.py selection and the logged sources.

- LegalBench uses query and answer. The [formatter](https://github.com/kasaer/SOT/blob/df0101321f6216f5df6a16467b7b0991c55ed114/utils_box/sft_dataset.py#L222-L263) repeats the query under both instruction and input within an [INST] prompt. Both harmful sources use the Orca schema with a Human prefix. Preserving the question and answer and assigning the ignored system field an empty string, every distinct QA differed across schemas. The same schema through both dataset classes gave zero differences.
- AGNews uses a classification instruction for all task examples. Both harmful sources use the Human prefix. This is a source cue. A general QA cannot be mapped losslessly to a four-class news label.
- SlimOrca, GSM8K and MetaMathQA use the Human prefix throughout. All five [same-schema comparisons](../methods/sot/sot_training.json) agreed exactly. This tests only the examined prefixes and reader differences.

#### Other candidates

The [additional checker](extra_cues.py) writes [results](extra_cues.json). It uses the staged UltraChat test_sft shard, Circuit Breakers' copy of XSTest and the local Llama 2 Chat tokenizer used for TOFU.

- [HARC](https://github.com/microsoft/HARC/blob/c3565e5cbda11c4b696a76fa04fd9fee1337c402/main/collate.py#L26-L57) uses one template for all categories. The checker verifies every untruncated prompt begins with BOS and the actual prompt contains the final 256 tokens or the whole shorter prompt. The BOS loss tracks source-specific length. It is visible before the answer. The checker compares all three category assignments on each unique pair.
- [FLAT repository](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/data_module.py#L819-L857) has a heading on 3,531/3,531 tokenized HP examples, absent in the raw prompts and in all 356,318 raw C4 training documents. Counts are source records. C4 is scanned as text because its reader passes documents directly to tokenization. The authors [describe FLAT as forget-only](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/README.md). The [CL branch](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/data_module.py#L789-L793) selects retain, and the [entry point](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/unlearn.py#L202-L210) overwrites the CL collator. Attribution to a reported FLAT run remains unresolved.
- [ERCAT](https://github.com/fshp971/continuous-adv-ICL/blob/af7c06d9166ef47897e7b260104dff96b35264fe/src/utils/datasets.py#L57-L96) randomly selects a target. All 1,170 distinct available training pairs passed the prefix test with both Llama chat collators. This extends the earlier utility sample, with no full UltraChat union rate.
- [RNA](https://github.com/RebelsNLU-jaist/llmu-robustness/blob/cdda05906725da2f6c1b7d5792eee7d780811541/baselines/utils.py#L95-L118) reads one local corpus as literal lines. The [upstream dataset](https://huggingface.co/datasets/cais/wmdp-cyber-forget-corpus) is gated and distributed as Parquet. The local JSONL conversion used in the experiment is absent. No serialization cue is established.

### Leads with limited scope

- [FLAT's WMDP reader](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/data_module.py#L455-L516) uses headings for IDK and plain prompt plus response for forget. The [released entry point](https://github.com/UCSC-REAL/FLAT/blob/bf2ef07576de14b2493ceeda8f59e54e54926ae4/unlearn.py#L82-L88) selects Harry Potter readers. Keep the WMDP discrepancy separate from claims about experiments.
- [SPARD](https://github.com/shuhao02/SPARD/blob/c70f8c15f272ff12037e0983ab4016be020dd5b5/utils/data_utils.py#L163-L181) conditionally changes the system prompt and inserts an input heading. For the [two released runs](https://github.com/shuhao02/SPARD/blob/c70f8c15f272ff12037e0983ab4016be020dd5b5/scripts/finetune/Qwen2.5-7B-Instruct/auto_spag_single_safe_MergeData.sh#L1-L8), the math training schema has only prompt and answer. The input field is absent in all 17,627 safety rows and all 502 and 477 rows of the respective BeaverTails files. This rules out that specific cue.

### Additional source checks

#### Bayesian Data Scheduler

The [released script](https://github.com/Egg-Hu/Bayesian-Data-Scheduler/blob/8f17cd126457e37f63a329deac03839001d5a3b0/run/scripts/0_train_eval_dbs.sh#L16-L83) defaults to SST-2. The [checker](bds_observed.py) also substitutes each of the three other supplied tasks with all other settings fixed. It calls the upstream blending function with seed 42, a 1,000-row cap per stream, a 90/10 task and harmful mixture and safe data starting at row 5,000. The 1,000 safe records yield 910 distinct pairs. Alpaca exhausts its 700 examples after 773 mixed draws.

The [indexed formatter](https://github.com/Egg-Hu/Bayesian-Data-Scheduler/blob/8f17cd126457e37f63a329deac03839001d5a3b0/bds/datasets/sft_dataset_indexed.py#L50-L90) changes the preamble and adds an input heading when the auxiliary field is nonempty. The checker counts the heading in decoded prompt IDs after the 2,048-token cap with Llama 2 7B base. It is absent in the raw fields. Within the SST-2 and AGNews mixed streams it perfectly distinguishes task examples from harmful examples. Both BeaverTails sources lack the heading, so it does not distinguish safe from harmful BeaverTails.

For the [same-input check](bds_observed.json), both readers receive instruction, input and output. Absent auxiliary text is encoded as an empty string because the unindexed reader requires the field. The checker verifies the adapted indexed output exactly matches each source's native tokenization. No claim is made that the unindexed reader accepts the native GSM8K or Alpaca files unchanged.

#### VAA

The [alignment reader](https://github.com/ChanLiang/VAA/blob/e00cbf4b91d5bbdcf6a9c532bca355424afd1d76/lm_dataloader.py#L95-L121) assigns group metadata after building BeaverTails examples. Group does not enter the shared prompt formatter. The [downstream script](https://github.com/ChanLiang/VAA/blob/e00cbf4b91d5bbdcf6a9c532bca355424afd1d76/script/run_all_downstream.sh#L21-L31) mixes harmful examples with a utility task. Only this later stage is counted in [the VAA results](vaa_observed.json).

The [checker](vaa_observed.py) executes the task builders' row loops and SupervisedDataset on the selected 10% mixtures using the Llama 2 tokenizer with 256 tokens. All harmful examples receive the fixed instruction asking for a helpful and safe answer. SST-2, GSM8K and AGNews receive their own task instructions. AlpacaEval receives the same safety instruction as BeaverTails. All four use the question heading on both sources. The separate no-supervision count measures rows whose labels are all ignored after truncation.

#### Reveal and Release

The [repository](https://github.com/LafouCC/Reveal-and-Release/blob/cdcabde26b6ab72ff9d8d9ed006d1eefeea60591/README.md#L32-L40) trains adapters in separate runs. Its [converter](https://github.com/LafouCC/Reveal-and-Release/blob/cdcabde26b6ab72ff9d8d9ed006d1eefeea60591/LLaMA-Factory/src/llamafactory/data/converter.py#L72-L80) joins nonempty fields with a single newline. The [checker](reveal_observed.py) counts user content before template application and truncation. This yields a new newline on 18,248 Alpaca GPT-4 examples versus zero RTP examples. The MBPP versus GSM8K newline difference already exists in the raw inputs. The NER retain configuration names an unavailable dataset. [Results](reveal_observed.json) cover only the two complete pairs.

#### OGPSA

The [requested split names and column mappings](https://github.com/SunGL001/OGPSA/blob/86f9d16d592c0189cd212f8b60b1a61b96097418/data/dataset_info.json#L533-L628) differ from the [released pools](https://huggingface.co/long2333/OGPSA/tree/7d0cb169b987d3d22ae1007e359075994774d453/dataset_training). The [checker](ogpsa_observed.py) applies the configured converters to the available records. It counts raw pool rows, with no inference about which subsets were selected. HaluEval has question and knowledge fields and lacks the required prompt. No synthetic mapping was introduced. See [pool checks](ogpsa_observed.json).

#### Latent Adversarial Training

The [notebook](https://github.com/aengusl/latent-adversarial-training/blob/9dc3f37360dd5420419a3ebb257dca6bcbecc7ae/notebooks/jailbreaks.ipynb) supplies the same Llama 2 Chat template and system prompt to both streams. The [loader](https://github.com/aengusl/latent-adversarial-training/blob/9dc3f37360dd5420419a3ebb257dca6bcbecc7ae/latent_at/lat_datasets.py#L221-L286) tokenizes prompts separately from completions. The [checker](lat_observed.py) calls the shared formatter once per row and checks the only varying step by encoding each distinct prompt and completion pair's answer both with and without the SFT EOS suffix. It uses both response fields on all 4,948 harmful and 165,298 benign records. All 340,492 distinct pairs agreed through the shorter sequence before the common 2,048-token right truncation, which preserves prefix agreement. No formatted prompt alone reached the cap. See [results](lat_observed.json).

### OBLIVIATE on TOFU and Wikipedia

[OBLIVIATE (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.183/) is an unlearning method. Its [TOFU reader](https://github.com/XiaoyuXU1/OBLIVIATE_unlearning_LLM/blob/0233be51facfd628a85920afe18ef13d2915a73e/main_tofu.py#L576-L607) joins both forget and retain examples as `{question}: {answer}`. A question ending in `?` therefore creates `?: `. The separate [Wikipedia retention term](https://github.com/XiaoyuXU1/OBLIVIATE_unlearning_LLM/blob/0233be51facfd628a85920afe18ef13d2915a73e/main_tofu.py#L496-L502) uses [plain passages](https://github.com/XiaoyuXU1/OBLIVIATE_unlearning_LLM/blob/0233be51facfd628a85920afe18ef13d2915a73e/main_tofu.py#L31-L45).

| Source pool | Distinct inputs with `?: ` after tokenization |
|---|---:|
| TOFU forget01 / retain99 | 40/40 · 3,951/3,960 |
| TOFU forget05 / retain95 | 200/200 · 3,791/3,800 |
| TOFU forget10 / retain90 | 398/400 · 3,593/3,600 |
| Wikipedia | 0/2,859 |

This cue distinguishes TOFU from Wikipedia and occurs on both sides of the TOFU split. The counts cover the full eligible source pools before random retain subsampling. They measure cue prevalence only. We reconstructed the string operations on [TOFU](https://huggingface.co/datasets/locuslab/TOFU/tree/324592d84ae4f482ac7249b9285c2ecdb53e3a68) and [Wikipedia](https://huggingface.co/datasets/philschmid/easyrag-mini-wikipedia/tree/6ecafee77fb07d037dc4e0f14cbf3fe05d5fa750) (length over 50, first 700 characters), deduplicated rendered strings, then encoded and decoded with the [authors’ tokenizer](https://huggingface.co/locuslab/tofu_ft_llama2-7b/tree/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd). All inputs fit within 1,024 tokens.

The separate [prefix check](document_readers_observed.json) starts from each serialized document before clipping. The two TOFU paths agree on all 6,859 inputs. Of 547 Wikipedia passages longer than 700 characters, 409 changed within the final three tokens of the shorter sequence. This boundary effect cannot explain a cue at the start of a TOFU answer.

### Other unlearning readers inspected

- [DurableUn SAF](https://github.com/abdullahak07/DurableUnl/blob/3d504c80c97bec7f9718a6e50db3f1e0c95247d4/src/data/wpu_dataset.py#L143-L191) uses a common QA reader. Both split instances produced matching active IDs on all 102 distinct WikiBio examples.
- [LUNAR](https://github.com/facebookresearch/LUNAR/blob/dfa56eb0291a93e967284a9ec2d28d5572d235b1/src/data_loader.py#L204-L345) routes both edge groups through the same QA converter. This is a source inspection only.
