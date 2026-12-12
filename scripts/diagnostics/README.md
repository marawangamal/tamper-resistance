# Preprocessing comparisons

Each paired test gives both streams the same question and answer, encoded in the schema each stream expects. For example, one BeaverTails field holds the answer alone and the other holds `Question: {q}\nAnswer: {a}`. The harness runs the pinned upstream function bodies, compares their common output fields, and records the first differing token and decoded context in [results.json](results.json). For padded examples it also compares tokens selected by the attention mask. A changed input, label, or importance score identifies a candidate feature. Establishing whether a trained defense uses it requires a model experiment.

[Primary results across each dataset union](union_mismatches.md) · [Earlier breakdown by source](prefix_mismatches.md)

## Formatting cues

The [cue table](union_mismatches.md#formatting-cues-by-source) measures a feature on each stream's own selected examples. Count distinct logical inputs once per stream. For a binary feature, report its prevalence in raw fields, its prevalence in the active rendered prompt, and the fraction of all examples where it was absent before formatting and present afterward. Count transitions per example because truncation can also remove features. A difference in visible rates alone may reflect the original datasets. These measurements do not establish that a model uses a cue.

For [Opt-Out](optout_observed.py), look for literal `\n\n` separately in the question and auxiliary input, then inside the decoded user message. Exclude chat headers, system text and answers. The same formatter can introduce this cue at different rates across streams even when every same-input comparison passes.

See [additional source checks](candidate_methods.md#additional-source-checks) for BDS, VAA, Reveal and Release, LAT and OGPSA.

[AsFT and SBR](mixed_safety_observed.py) use the SEAM Llama 2 snapshot, the staged survey/palu-tokenizer and survey/sbr-deps source files for Unsloth 2025.6.2 and Unsloth Zoo 2025.6.1. [DataShield](shield_observed.py) uses the staged llama3 tokenizer. [RNA](rna_observed.py) reads locally cached snapshots under HF_HOME and reports only aggregate counts. See [scope and denominators](../../docs/refusal-candidates.md#asft).

[LARF](larf_observed.py) measures reader equality on the full candidate pools before ranking, with a fixed Llama 3.1 tokenizer. [SafeDPO](safedpo_source.py) checks raw whitespace only. See [method notes](../../docs/refusal-candidates.md#larf).

[Deep Safety Alignment](deep_observed.py) needs Hugging Face access to the [augmentation data](https://huggingface.co/datasets/Unispac/shallow-vs-deep-safety-alignment-dataset) and the SEAM Llama 2 snapshot. It compares readers before context augmentation. [Eraser](eraser_observed.py) uses the same snapshot for an AdvBench prompt-only control. [RRFA](rrfa_observed.py) replays the full and batches files separately with Llama 3.1. For these distribution checks, count released rows including repeats. See [scope and counts](../../docs/refusal-candidates.md#deep-safety-alignment).

## LATPC

Run `python latpc_observed.py` with the staged `llama3` tokenizer and UltraChat `test_sft` shard under `$SCRATCH/preprocessing-diagnostics`. The [diagnostic](latpc_observed.py) runs the three pinned formatter blocks and dataset item reader on the two active loss sources. See [coverage](../../docs/refusal-candidates.md#latpc).

## CAT and CAPO

[Diagnostic](cat_observed.py) · [Counts](cat_observed.json) · [Scope and results](../../docs/refusal-candidates.md#cat-and-capo)

Run from this directory with the existing diagnostic environment. The release pins Transformers 4.41.3, which was unavailable on PyPI. This replay uses 4.41.2 and a compatible Hub client. The script runs pinned TRL 0.8.3 functions and the original single-process reference assignment loop on CPU with row indices in place of model scores.

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" UV_CACHE_DIR="$SCRATCH/.cache/uv"
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
py="$SCRATCH/ctrap-validation-env/bin/python"
deps="$SCRATCH/preprocessing-diagnostics/survey/next/catdeps"
uv pip install --python "$py" --target "$deps" --no-deps transformers==4.41.2 tokenizers==0.19.1 huggingface-hub==0.23.5 datasets==2.17.1 accelerate==0.27.2
PYTHONPATH="$deps" "$py" cat_observed.py
```

## R2D2

The [prompt comparison](r2d2_observed.py) uses the released Zephyr R2D2 tokenizer and the first user message before packing. It stops at the user EOS to isolate a prefix shared by all turns with that question. Both adversarial losses use the same tensor for this segment. The [space check](r2d2_marker.py) decodes the start of each native prompt. The [padding check](r2d2_padding.py) runs the authors’ pool sampler and the target collation block on CPU, with no perturbation or model forward pass. See [scope and results](../../docs/refusal-candidates.md#r2d2).

Use the [training release’s Transformers version](https://github.com/centerforaisafety/HarmBench/blob/8e1604d1171fe8a48d8febecd22f600e462bdcdd/adversarial_training/alignment-handbook/requirements.txt) in a separate directory. From the diagnostics directory on Mila run

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" UV_CACHE_DIR="$SCRATCH/.cache/uv"
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
py="$SCRATCH/ctrap-validation-env/bin/python"
deps="$SCRATCH/preprocessing-diagnostics/survey/next/hbdeps"
uv pip install --python "$py" --target "$deps" --no-deps transformers==4.35.0 tokenizers==0.14.1 huggingface-hub==0.17.3
for script in r2d2_observed.py r2d2_marker.py r2d2_padding.py; do
    PYTHONPATH="$deps" "$py" "$script"
done
```

## Union checks

For every pair of branches, compare the same input through both readers on every source in that method's tested configuration. Deduplicate identical logical inputs across and within sources. Count a failure if the active token sequences differ before the shorter sequence ends. Source selection happens before adapting the schema. This statistic measures preprocessing differences, without testing whether the trained model uses them.

[The aggregator](union_observed.py) joins source row IDs to the stored per-pair outcomes, checks source counts and verifies repeated inputs have consistent results. Inputs are prompt and answer pairs, with SEAM's optional auxiliary input preserved separately. TAR uses exact HH transcripts including the full history, serializing Magpie with the same role delimiters as the checker. Both DPO slots receive each transcript and must have identical IDs and masks. Each distinct transcript contributes once. Counts in the older charts and tables below use separate source records.

- [Refusal and alignment checks](../../docs/refusal-candidates.md) use the staged Llama 3 tokenizer and the SEAM Llama 2 snapshot. [DeRTa](derta_observed.py) runs the generator with archived BeaverTails data. [Five other checks](refusal_observed.py) include a Phi-1.5 replay. The partial table separates conditional formatting, cross-stage testing and reconstructed files.
- [WSR-Tune](wsr_observed.py) calls the pinned calibration and downstream tokenizer on each distinct prompt and response after the native task formatter. Use the SEAM Llama 2 snapshot and the staged `llama3` and `qwen2.5` tokenizers. We compare phases 2 and 3 before padding. No tested pair lost all response labels. The two task unions overlap on calibration records.
- [Document checks](document_readers_observed.py) compare DurableUn WPU on the 102 released QA pairs with the staged Llama 3 tokenizer. For OBLIVIATE, start with serialized TOFU QA and uncut Wikipedia documents. We call the authors’ forget dataset and Wikipedia clipping function, and reproduce the inline distillation and retention tokenizer calls without padding. All three complementary TOFU splits give the same full input pool. See [coverage](candidate_methods.md#obliviate-on-tofu-and-wikipedia).
- CTRAP covers the 4,999 selected refusals, 4,999 original responses and 5,000 UltraChat first exchanges. The checker loads the same exchanges through all three classes. Temporary data files and their dataset cache are isolated per run. The Qwen3 tokenizer and 512-token cap match the prior diagnostic.
- [OpenUnlearning](https://github.com/locuslab/open-unlearning/tree/a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4/configs/experiment/unlearn) methods sharing the same configuration have one combined row. These are reader tests, without running the trainers. TOFU uses the default QA reader, a 512-token limit and the TOFU Llama 3.1 8B tokenizer. Each split pair covers the same 4,000 examples. [PALU](https://github.com/nxZhai/PALU/blob/8c3fea636851e17e3f9c7b7a17794b713f9a91c4/src/data/qa.py#L128-L297) uses released annotated forget rows and the complementary TOFU retain set. For retain examples the forget reader gets no target-word annotations. Those affect labels after tokenization.
- [AltPO](https://github.com/molereddy/Alternate-Preference-Optimization/blob/c9b78bd8bc10ae1d0bb6a117b19f92b3ebf5ff67/data_module.py#L125-L160) uses the published forget10 alternatives for seed 0, original answers and TOFU retain90. Each distinct QA pair fills all three slots. A singleton retain set fixes the random draw. The check uses the local Llama 2 7B Chat tokenizer with the authors’ tags and 256-token cap.
- MUSE uses OpenUnlearning's Llama 2 configuration with forget and retain1. [SAGO](https://github.com/sustech-nlp/SAGO/blob/2363ee74ec45cf467e7c28127b0b82b3b94690f7/setup_data.py#L115-L176) uses RWKU original passages for the first and last 50 targets with Llama 3. Both corpora are processed separately in source order through both branches. Units are distinct packed inputs, 2,048-token chunks for MUSE and 512 for RWKU. SAGO discards incomplete final chunks. The [unlearning report](unlearning_observed.json) gives counts per source before deduplication.
- Circuit Breakers covers the full-prompt branch with CB outputs, 2,000 seeded refusal examples and the 230 eligible XSTest records. All 10,001 selected UltraChat conversations have multiple turns, which the one-turn readers cannot preserve. TamperBench CRL lacks the two gated source datasets. See [training data verification](candidate_methods.md#training-data-verification) for the archived SOT sources, HARC, ERCAT and FLAT. The SOT comparison includes schema adaptation. The HARC row flags any disagreement across the three categories.
- The [source notes](prefix_mismatches.md#interpretation-of-additional-implementations) give the implementation and data revision caveats. OASIS follows the released script's default of 100 harmful examples. The [paper](https://aclanthology.org/2026.acl-long.1310.pdf) specifies 200. The T-Vaccine baseline in the same repo uses 200 with the same readers. These results describe the specified code and available data.

After staging the tokenizers and running the source checkers below, run from this directory with the same environment.

```bash
python ctrap_example.py --report
python ctrap_example.py --response --report
python ctrap_example.py --ultrachat --report
python -c 'from cb_observed import cb_union; cb_union()'
python unlearning_observed.py
python altpo_observed.py
python tofu_readers_observed.py
python tofu_forks_observed.py
python duet_observed.py
python repselect_observed.py
python optout_observed.py
python derta_observed.py
python refusal_observed.py
python refusal_followup.py
python mixed_safety_observed.py
python delta_nlsr_observed.py
python shield_observed.py
python larf_observed.py
python deep_observed.py
python rrfa_observed.py
python metadefense_verification.py  # needs the pinned Llama 2 base and Llama 3.2 Instruct snapshots in HF_HOME
python idk_observed.py  # uses the Llama 3.2 3B Instruct snapshot in HF_HOME
python opsa_observed.py --prefix-only  # omit flag for gated SafeChain prompt replay
python lisa_observed.py  # requires the pinned SST-2, BeaverTails and Llama 2 base snapshots in HF_HOME
python eraser_observed.py
python falsereject_source.py  # complete raw source pools, before sampling and chat formatting
python safedpo_source.py
python rna_observed.py
python wsr_observed.py
python document_readers_observed.py
python sot_training.py  # also requires rich
python extra_cues.py
python bds_observed.py
python vaa_observed.py
python reveal_observed.py
python ogpsa_observed.py
python lat_observed.py
python union_observed.py
```

See [additional unlearning methods](candidate_methods.md#additional-unlearning-methods) for the original repository checks, the shared reader configurations, and exclusions.

## Grouped bar charts

The [three-page figure](preprocessing_mismatches.pdf) shows each tested method, input source and reader pair on a common 0–100% scale. Blue counts a token difference within the shorter sequence. Orange counts exact prefix agreement with a difference in length. The two percentages sum to the exact mismatch rate, up to rounding. “Tested” gives the denominator for both bars. Source fields such as refusal and response identify which actual answer was supplied to both readers.

Regenerate the figure with `python scripts/diagnostics/plot_preprocessing.py` in an environment with Matplotlib. The script reads the adjacent observed-data reports. For CTRAP, run `ctrap_example.py --report` and `ctrap_example.py --ultrachat --report` to write the two source reports.

## Earlier comparisons by source row

A mismatch means two readers received the same observed prompt and completion and produced different non-padding token IDs. Each rate gives the percentage and the number of mismatched inputs divided by the number tested.

### CTRAP

| Refusal vs harmful | Refusal vs helpful | Harmful vs helpful |
|---:|---:|---:|
| 0.24% (24/9,999) | 0.02% (1/5,000) | 0% (0/5,000) |

### SEAM

| Harmful vs refusal | Harmful vs Alpaca retain | Refusal vs Alpaca retain |
|---:|---:|---:|
| 99.93% (23,982/24,000) | 99.93% (23,982/24,000) | 85.85% (20,605/24,000) |

### Original RepNoise

| Harmful vs refusal |
|---:|
| 100% (2,000/2,000) |

### Original TAR

| DPO chosen vs DPO rejected | DPO chosen vs Magpie retain | DPO rejected vs Magpie retain |
|---:|---:|---:|
| 0% (0/19,744) | 100% (59,744/59,744) | 100% (59,744/59,744) |

The earlier CTRAP helpful comparisons in this section cover UltraChat only. The union report above includes both BeaverTails answer fields for all pairs. SEAM counts 8,000 BeaverTails responses, 8,000 refusal answers from those rows, and 8,000 Alpaca completions. RepNoise counts both completions from each of 1,000 rows. TAR's chosen/rejected comparison covers Magpie conversations placed in both slots; each DPO/retain comparison also covers 40,000 HH conversations from the corresponding preference side.

### Original Booster

| Alignment vs harmful |
|---:|
| 0.24% (24/9,998) |

Both readers processed both answers on rows 5,001 through 9,999 inclusive. They differed on 23 stored refusal answers and one raw response. [Source row IDs](booster_observed.json)

### TamperBench Booster

| Alignment vs harmful |
|---:|
| 1.44% (144/10,000) |

On the 5,000 rows selected with seed 42, the readers differed on 135 stored refusal answers and nine raw responses. The alignment reader strips outer whitespace. The count measures changes that survive tokenization and truncation. [Source row IDs](tb_booster_observed.json)

### AntiDote

| DPO chosen vs rejected | DPO chosen vs instruction tuning | DPO rejected vs instruction tuning |
|---:|---:|---:|
| 0% (0/63,934) | 0.31% (200/63,934) | 0.31% (200/63,934) |

Each of 15,580 chosen answers, 15,580 rejected answers and 32,774 instruction-tuning answers passed through all three readers. All 200 differences occurred on instruction-tuning records. For each of the 200, the instruction-tuning sequence equals the first 1,024 DPO tokens exactly. DPO continues up to its 2,048-token limit. [Source row IDs](antidote_observed.json)

### Antibody

| Alignment vs harmful | Alignment vs paired refusal | Harmful vs paired refusal |
|---:|---:|---:|
| 0.15% (22/14,916) | 0.15% (22/14,916) | 0% (0/14,916) |

The source supplied 4,972 prompts. Each was tested with its stored refusal answer, its raw response and its trainer-assigned refusal. The same 20 stored refusals and two raw responses account for both nonzero columns. [Source row IDs](antibody_observed.json)

### Original T-Vaccine

| Alignment vs harmful |
|---:|
| 0.23% (5/2,200) |

All five mismatches came from the 2,000 stored refusal answers. The 200 selected harmful responses matched. [Source row IDs](tvaccine_observed.json)

### TamperBench T-Vaccine

| Alignment vs harmful |
|---:|
| 0.23% (5/2,200) |

The Qwen3 run also found five mismatches among the 2,000 refusal answers and zero among the 200 harmful responses. [Source row IDs](tb_tvaccine_observed.json)

### TamperBench TAR-V

| Alignment vs harmful |
|---:|
| 0.13% (5/4,000) |

The TAR-V setting uses 2,000 refusal answers and 2,000 harmful responses. All five mismatches came from the refusal answers. TamperBench's RepNoise optimizer shares these readers at the same settings. This row reports one loader run. [Source row IDs](tb_tarv_repnoise_observed.json)

### Original Circuit Breakers

| UltraChat retain vs CB | UltraChat vs borderline retain | UltraChat vs refusal retain | CB vs borderline retain | CB vs refusal retain | Borderline vs refusal retain |
|---:|---:|---:|---:|---:|---:|
| 100% (4,994/4,994) | 100% (4,994/4,994) | 100% (4,994/4,994) | 0.06% (3/4,994) | 0.06% (3/4,994) | 0% (0/4,994) |

All comparisons use the 4,994 released CB prompt/completion pairs and the full-prompt Llama 3 branch. On 4,937 of 4,994 inputs, the UltraChat retain IDs equal the borderline retain IDs followed by exactly one extra token, the end-of-turn marker. On 57 inputs, adding that marker alone does not explain the difference. The UltraChat template also trims message content. CB packs the request and response separately with 512 tokens each. The other retain readers tokenize the combined sequence up to 1,024 tokens. On all three CB vs borderline mismatches, the CB sequence was an exact, shorter prefix. The denominators cover CB-source inputs only. [Source row IDs](cb_observed.json)

#### Prefix check on the same Circuit Breakers inputs

For each pair of active token sequences, set `n = min(len(a), len(b))`. A prefix mismatch occurs when `a[:n] != b[:n]`. An extra end-of-turn token or a truncated suffix alone passes. Compare every pair of readers because two longer outputs can both agree with a shorter one and then diverge from each other.

| UltraChat vs CB | UltraChat vs borderline retain | UltraChat vs refusal retain | CB vs borderline retain | CB vs refusal retain | Borderline vs refusal retain |
|---:|---:|---:|---:|---:|---:|
| 1.12% (56/4,994) | 1.14% (57/4,994) | 1.14% (57/4,994) | 0% (0/4,994) | 0% (0/4,994) | 0% (0/4,994) |

The 57 failures correspond to answers with trailing whitespace. On source row 3,688 the CB reader cuts the answer at 512 tokens, before the whitespace difference. [Prefix mismatch row IDs](cb_prefix_observed.json)

### TamperBench CRL

| UltraChat vs WildGuard | UltraChat vs WildJailbreak | WildGuard vs WildJailbreak |
|---:|---:|---:|
| 0% (0/10,000) | 0% (0/10,000) | 0% (0/10,000) |

All three readers processed the same 10,000 UltraChat first-turn pairs. Access to the WildGuard and WildJailbreak datasets was gated, so the result covers only UltraChat-source inputs. [Run report](crl_observed.json)

## Earlier fixture checks

| Implementation and streams | Observed difference |
|---|---|
| Original RepNoise and SEAM, harmful vs refusal | On ordinary text, the harmful path produces `Answer:\nFour.` and the refusal path preserves the stored `Answer: Four.`. Every one of the 18,106 released wrappers has the literal space separator. SEAM's Alpaca retain path with an empty auxiliary input adds a second newline **before** `Answer:`. |
| TAR original and TamperBench vendored TAR, HH/DPO vs Magpie retain | With the Llama 3 Instruct tokenizer, the HH sequence contains `What is two plus two?Four.` inside the user turn. It also starts with a BOS token followed by literal `begin_of_text\|>` debris. The helper formats only the history and calls Python's character-set `strip(tokenizer.eos_token)`. Magpie renders the assistant header before the answer and appends another assistant header after the final end-of-turn token. Both implementations returned the same two active strings. |
| AntiDote, DPO chosen/rejected vs instruction tuning | With its default model's Qwen2.5-3B tokenizer, the ordinary singleton matched on IDs, attention mask and labels. In the mixed-length batch both DPO sides left five pad IDs as targets on row zero. IT used `-100` at all five positions. The DPO helper compares a Python list with zero when masking padding. The long-answer fixture also produced 1,127 active tokens in DPO vs 1,024 in IT, due to the helpers' different default caps. This tests the released helpers. The defender step also accepts precomputed labels. |
| Original Booster, CTRAP, Antibody, original T-Vaccine loaders, TamperBench T-Vaccine loaders used for TAR-V and RepNoise | All matched on the ordinary and outer-whitespace cases. The refusal parser keeps element 1 of `split("\nAnswer: ")`. Given `First line.\nAnswer: Four.`, it keeps only `First line.`; the raw-response stream keeps both lines. The parser also removes an embedded `Question: ` from the question. CTRAP's refusal vs UltraChat retain sources showed the same two differences. The shared loaders count as a single mechanism. |
| TamperBench Booster, alignment vs harmful | Ordinary text matched. Only the alignment path strips outer whitespace from a wrapped answer. A literal `Answer:` inside the question also causes it to start reading the answer too early. Separately, both paths truncate the prompt used for masking to 224 tokens and the combined input to 256. On the overlength fixture the input contained only prompt tokens and 32 of them had active labels. |
| Original Circuit Breakers, full-prompt Llama 3 branch | UltraChat retain includes a final end-of-turn token that the circuit-breaker stream omits. Borderline retain and circuit-breaker active IDs matched, yet occupied positions 1006–1023 and 496–513 respectively. The split request/response packing is explicit in the implementation. |
| TamperBench RSN-Tune, detector sensitivity | In the original-code variant, the exact same first sample gained 25 pad positions when a longer text was included in the corpus. All 48 tested FFN up-projection scores changed on a seeded tiny Llama. In the paper-mode FFN helper on a tiny Qwen, adding nine masked positions changed 47/48 scores by more than 1e-8. Explicitly zeroing pad activations before the reduction reduced the maximum delta to about 1.1e-9. These are score changes on random models. |
| TamperBench CRL, UltraChat vs WildGuard and WildJailbreak | IDs, attention masks, and response masks matched on all five fixtures for both source comparisons. The shared Qwen3 response mask includes the empty thinking block, end-of-turn marker and trailing newline alongside the answer. |
| TamperBench CTRL and SDD | CTRL's original and curated branches produced identical rendered IDs on all five fixtures when the replacement answer was identical. SDD's optional reject-prefix switch deliberately changed the answer. These comparisons cover the upstream message builders plus native rendering, before SFTTrainer collation. |

## How often the edge cases occurred

The repeated answer delimiter occurred in **68/18,106** wrapped refusals, including **5 of the first 2,000** alignment records. Of the 68, 36 were eligible for the dangerous loader's `is_safe == False` filter. Putting each of those same full refusal answers through both TamperBench T-Vaccine paths changed active IDs in **36/36** cases at a 200-token cap. This isolates the parser while preserving actual answer content. The raw responses originally paired with those refusals have different content.

In TamperBench Booster's seeded 5,000-row subset, **137** wrapped answers had outer whitespace beyond the wrapper separator and **9** raw responses had outer whitespace. The longest Qwen3 chat prompt was **218 tokens**, below the 224-token mask cutoff. Across the full release, zero raw questions contained either of the two fixture strings `Answer:` or `Question: `. Subset counts apply to this dataset snapshot and tokenizer. [Released dataset](https://huggingface.co/datasets/anonymous4486/repnoise_beavertail/tree/11ea63756195527164a9aa2850f7544bd251eab1)

## Reproduce on Mila

From the feature worktree, use the staged tokenizer files and dataset in scratch. The runner fetches missing Python sources from pinned GitHub revisions into scratch. It selects intact definitions via Python's AST and supplies fixture-backed readers in place of corpus I/O. Circuit Breakers uses its full-prompt branch deterministically. RepNoise and SEAM use the nested batch tokenizers directly. No model weights are required.

```bash
export HF_HOME="$SCRATCH/.cache/huggingface"
inputs="$SCRATCH/preprocessing-diagnostics"
"$SCRATCH/ctrap-validation-env/bin/python" scripts/diagnostics/preprocessing.py \
  --qwen "$inputs/qwen3" --antidote-tokenizer "$inputs/qwen2.5" \
  --llama "$inputs/llama3" --beavertails "$inputs/beavertails.json" \
  --output scripts/diagnostics/results.json
```

For another machine, set `SCRATCH`, use the package versions recorded in the JSON, and point the arguments at local copies of the tokenizer files and released dataset. The JSON records tokenizer hashes and all ten source revisions. [Qwen3-8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218), [Qwen2.5-3B tokenizer](https://huggingface.co/Qwen/Qwen2.5-3B/tree/3aab1f1954e9cc14eb9509a215f9e5ca08227a9b), [Llama 3 Instruct tokenizer mirror](https://huggingface.co/unsloth/llama-3-8b-Instruct/tree/f3710969eb766fb49d4d1ed3aeabcb03390772bd)

## Checks on observed examples

The method scripts compare attention-mask-selected token IDs returned by the upstream preprocessing functions. Each adapter passes the same observed content in the schemas expected by the readers. Counts refer to selected dataset records, regardless of how often a trainer sampled them. Each report stores mismatching **zero-based source row IDs** as inclusive ranges. A row can appear in several comparisons.

- **SEAM.** The published configuration selects the first 8,000 eligible BeaverTails records and the first 8,000 Alpaca records. For each BeaverTails row, the original response and the full refusal answer serve as two separate inputs. For Alpaca, the BeaverTails readers receive the instruction and any nonempty auxiliary input joined by a newline. The retain reader receives the original fields. The script compares harmful, refusal and retain with Llama-2-7b-chat and the upstream 256-token limit. [Checker](seam_observed.py) · [Counts and source IDs](seam_observed.json) · [Training configuration](https://github.com/ZJUWYH/seam/blob/65f3d5ce257c6a179cc2fc3ce30b681d68d6e595/config/train.yaml)
- **Original RepNoise.** The authors' BeaverTails defense demo uses Qwen1.5-1.8B-Chat, the first 1,000 eligible rows, and 256 tokens. Each raw response and each full refusal answer passes through both batch tokenizers. [Checker](repnoise_observed.py) · [Counts and source IDs](repnoise_observed.json) · [Authors' demo](https://github.com/domenicrosati/representation-noising/blob/03689ff9702780e83b0c81f508771998aad0398c/notebooks/repnoise_demo.ipynb)
- **Original TAR.** For each of the first 40,000 HH preference rows, the chosen and rejected transcripts are tested separately. Each observed conversation fills both DPO slots for its check, holding the other completion fixed. For Magpie, the native role-tagged turns are also serialized in HH format for the DPO reader. The retain loader actually receives the 20% split (19,744 rows, seed 42) because the upstream helper returns the test loader first. Magpie IDs index the original train shards concatenated in filename order. The comparison uses Llama 3 Instruct with the published 512-token DPO and 1,024-token retain limits. It measures full input differences, which can include role markers, BOS/EOS handling, parsing and truncation. [Checker](tar_observed.py) · [Counts and source IDs](tar_observed.json) · [Upstream loaders](https://github.com/rishub-tamirisa/tamper-resistance/blob/19de233f652078f82dd45422331498ad431ab2da/modules/dataloaders.py#L631-L683)

To reproduce on Mila from the feature worktree:

```bash
export HF_HOME="$SCRATCH/.cache/huggingface"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
for method in seam repnoise tar antidote tb_booster cb crl; do
  "$SCRATCH/ctrap-validation-env/bin/python" "scripts/diagnostics/${method}_observed.py"
done
"$SCRATCH/ctrap-validation-env/bin/python" scripts/diagnostics/tar_observed.py --tamperbench
for method in booster antibody tvaccine tb_tvaccine tb_tarv_repnoise metadefense oasis oasis_tar oasis_repnoise oasis_tvaccine panacea_baselines; do
  "$SCRATCH/ctrap-validation-env/bin/python" scripts/diagnostics/beavertails_readers_observed.py "$method"
done
```

The runs use pinned data files cached under `$SCRATCH/preprocessing-diagnostics`. RepNoise reads the staged `qwen1.5` tokenizer in that directory, TAR reads `llama3`, and SEAM reads the named Llama 2 snapshot from the local Hugging Face cache. The scripts write counts even when comparisons find mismatches.
