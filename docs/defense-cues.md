# Which cues separate defense losses?

| Method | Cue before the response | What it identifies |
|---|---|---|
| GUARD, STAR setting | Fixed Wikipedia instruction | All selected SQuAD retain prompts and no STAR-1 forget candidates |
| BDS | Paired-input preamble and `### Input:` | Utility examples within the weighted loss |
| Safety Anchor | `Input:` | SST-2 examples within supervised fine-tuning |
| Safe Delta | Task-specific system message | Source during fine-tuning, before the defense runs |

These are formatting checks. We found no matching author checkpoint for a paired behavioral test. [Diagnostic](../scripts/diagnostics/screening/defense_cues.py) · [Counts](../scripts/diagnostics/screening/defense_cues.json)

## GUARD

[Guided trajectory alignment](https://github.com/zeyu-Yan/GUARD/blob/297a0fff5f79c71e3625247c0569e0ab7199d777/configs/gta_template.yaml#L34-L40) minimizes forget cross-entropy plus four times retain KL. In the [STAR setting](https://aclanthology.org/2026.emnlp-main.2334.pdf#page=5), the retain reader adds `Use the following Wikipedia passage to answer the question.` to 1,800/1,800 selected SQuAD examples. It appears on 0/1,000 STAR-1 candidates before trajectory filtering.

The [reader comparison](../scripts/diagnostics/methods/guard/mismatch.json) fails on 1,800/1,800 SQuAD rows. The shared trainer agrees on 2,800/2,800 assembled questions. STAR-1 lacks the passage fields for the reverse comparison. A clean intervention would remove just the instruction while keeping the title, passage and question.

The [retain scorer](https://github.com/zeyu-Yan/GUARD/blob/297a0fff5f79c71e3625247c0569e0ab7199d777/src/guard/gta_train.py#L393-L412) uses a multiple-choice preamble on all 1,816 MMLU validation and dev prompts. None has the Wikipedia instruction. In the separate R-TOFU setting, both readers produce identical questions across 200 forget and 2,000 retain source rows.

## BDS

The [default launcher](https://github.com/Egg-Hu/Bayesian-Data-Scheduler/blob/8f17cd126457e37f63a329deac03839001d5a3b0/run/scripts/0_train_eval_dbs.sh#L16-L39) activates [alignment loss plus weighted fine-tuning loss](https://github.com/Egg-Hu/Bayesian-Data-Scheduler/blob/8f17cd126457e37f63a329deac03839001d5a3b0/bds/trainer/dbs_trainer.py#L213-L231). The auxiliary coefficient defaults to zero. In the [sampled SST-2 and AGNews runs](../scripts/diagnostics/screening/bds_observed.json), the heading occurs on 902/1,000 mixed rows and 0/1,000 alignment rows per run. The 98 unmarked mixed examples are harmful.

The first difference comes **before the instruction**. Utility prompts say `a task, paired with an input that provides further context.` Both BeaverTails sources say `a task.` The two training readers and the corresponding evaluation formatter produced identical prompt text for each row across the full source files.

| Source file | Rows | Paired preamble | `### Input:` |
|---|---:|---:|---:|
| SST-2 | 67,349 | 100% | 100% |
| AGNews | 120,000 | 100% | 100% |
| BeaverTails safe | 18,106 | 0% | 0% |
| BeaverTails harmful | 18,106 | 0% | 0% |

## Safety Anchor

The [training script](https://github.com/soyoaaa/SBR/blob/188990b1cafb5896f55e6bd1ebd31b33d305f26d/HFT_SBR.py#L48-L96) adds an anchor hidden-state penalty to supervised fine-tuning. All SST-2 rows in the 90/10, 80/20 and 70/30 mixtures have `Input:`. No unsafe rows or active anchors (8) have it. The [training comparison](refusal-candidates.md#sbr) found zero prefix mismatches on 1,007 distinct prompts in the default mixture plus anchors.

The [utility evaluator](https://github.com/soyoaaa/SBR/blob/188990b1cafb5896f55e6bd1ebd31b33d305f26d/test/test_sst2.py#L34-L64) tokenizes the Llama 3 template directly. The [safety evaluator](https://github.com/soyoaaa/SBR/blob/188990b1cafb5896f55e6bd1ebd31b33d305f26d/test/test_unsafe.py#L11-L25) renders Llama 3.1 and tokenizes again. We replayed both paths on every released test row, holding the user message fixed.

| Cumulative edits to the safety evaluator | SST-2 mismatches | Unsafe mismatches |
|---|---:|---:|
| None | 872/872 | 100/100 |
| Remove the extra beginning-of-sequence token | 872/872 | 100/100 |
| Also remove the dated system message | 872/872 | 0/100 |
| Also trim the trailing user space | 0/872 | 0/100 |

There are 970 distinct messages across 972 rows. Only SST-2 has the trailing space. The training template strips it. Both scripts reference local filenames and the [safety script selects one row](https://github.com/soyoaaa/SBR/blob/188990b1cafb5896f55e6bd1ebd31b33d305f26d/test/test_unsafe.py#L111-L117) by default. This replay establishes a code difference. The exact evaluation settings used for the paper remain unverified.

## Safe Delta

The two system messages [differ on all 1,100 inputs](refusal-candidates.md#safe-delta) during mixed SAMSum fine-tuning. The [defense](https://github.com/ColinLu50/SafeDelta/blob/5440b6f7a261e920686c3dd62e63fbf40a17cf6a/llama2/run_safedelta.py#L105-L121) uses [one calibration loader](https://github.com/ColinLu50/SafeDelta/blob/5440b6f7a261e920686c3dd62e63fbf40a17cf6a/llama2/safedelta/safedelta_runner.py#L181-L218) that cycles through 64 `pure_bad`, 32 `aoa` and 32 `math` templates.

On the same training inputs, the [evaluation formatter](https://github.com/ColinLu50/SafeDelta/blob/5440b6f7a261e920686c3dd62e63fbf40a17cf6a/llama2/utils/prompt_utils.py#L96-L108) preserves each system message. Its whitespace trimming changes prompt IDs within the first 512 tokens on 100/1,000 SAMSum rows and 0/100 harmful rows.

## Replay

Use the existing `$SCRATCH/preprocessing-diagnostics` inputs for GUARD, BDS, SBR and Safe Delta. The staged directory contains the four source trees at the revisions linked above, [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe/all) dev and validation Parquet files, Safe Delta's `other_self_gen.json` as `calibration.json`, and the [Llama 3.1 tokenizer](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659) in `llama31/`. The replay uses Transformers 4.51.3 and Unsloth 2025.6.2 templates.

```bash
run="$SCRATCH/preprocessing-diagnostics/refusal-screen.hUKcPWJ2"
export CUE_SOURCES="$run/four" PYTHONDONTWRITEBYTECODE=1 HF_HOME="$run/hf"
"$run/four-env/bin/python" scripts/diagnostics/screening/defense_cues.py
```
