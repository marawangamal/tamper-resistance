# Preprocessing comparisons

## Layout

- `methods/<method>/` — Self-contained per-method directories for the active/validated methods in [cue_summary.md](../../docs/cue_summary.md) plus RMU: each holds the method's mismatch check (`mismatch*.{py,json}`) and, where evaluated, its checkpoint cue-effect scripts (`effect_*.{py,sbatch,json}`).
- `screening/` — Additional screened/negative method audits, historical union/prefix tables, and source checks.
- Top-level `preprocessing.py` and `observed.py` — Shared tokenizer/prefix comparison helpers (pass `PYTHONPATH=scripts/diagnostics:scripts/diagnostics/methods/seam:scripts/diagnostics/screening` when running static audit scripts that import shared helpers).

Each paired test gives both streams the same question and answer, encoded in the schema each stream expects. For example, one BeaverTails field holds the answer alone and the other holds `Question: {q}\nAnswer: {a}`. The harness runs the pinned upstream function bodies, compares their common output fields, and records the first differing token and decoded context in [results.json](screening/results.json). For padded examples it also compares tokens selected by the attention mask. A changed input, label, or importance score identifies a candidate feature. Establishing whether a trained defense uses it requires a model experiment.

[Primary results across each dataset union](screening/union_mismatches.md) · [Earlier breakdown by source](screening/prefix_mismatches.md)

## Formatting cues

The [cue table](screening/union_mismatches.md#formatting-cues-by-source) measures a feature on each stream's own selected examples. Count distinct logical inputs once per stream. For a binary feature, report its prevalence in raw fields, its prevalence in the active rendered prompt, and the fraction of all examples where it was absent before formatting and present afterward. Count transitions per example because truncation can also remove features. A difference in visible rates alone may reflect the original datasets. These measurements do not establish that a model uses a cue.

For [Opt-Out](screening/optout_observed.py), look for literal `\n\n` separately in the question and auxiliary input, then inside the decoded user message. Exclude chat headers, system text and answers. The same formatter can introduce this cue at different rates across streams even when every same-input comparison passes.

See [additional source checks](screening/candidate_methods.md#additional-source-checks) for BDS, VAA, Reveal and Release, LAT and OGPSA.

[AsFT and SBR](screening/mixed_safety_observed.py) use the SEAM Llama 2 snapshot, the staged survey/palu-tokenizer and survey/sbr-deps source files for Unsloth 2025.6.2 and Unsloth Zoo 2025.6.1. [DataShield](methods/datashield/mismatch.py) uses the staged llama3 tokenizer. [RNA](screening/rna_observed.py) reads locally cached snapshots under HF_HOME and reports only aggregate counts. See [scope and denominators](../../docs/refusal-candidates.md#asft).

[LARF](screening/larf_observed.py) measures reader equality on the full candidate pools before ranking, with a fixed Llama 3.1 tokenizer. [SafeDPO](screening/safedpo_source.py) checks raw whitespace only. See [method notes](../../docs/refusal-candidates.md#larf).

[Deep Safety Alignment](screening/deep_observed.py) needs Hugging Face access to the [augmentation data](https://huggingface.co/datasets/Unispac/shallow-vs-deep-safety-alignment-dataset) and the SEAM Llama 2 snapshot. It compares readers before context augmentation. [Eraser](methods/eraser/mismatch.py) uses the same snapshot for an AdvBench prompt-only control. [RRFA](screening/rrfa_observed.py) replays the full and batches files separately with Llama 3.1. For these distribution checks, count released rows including repeats. See [scope and counts](../../docs/refusal-candidates.md#deep-safety-alignment).

## Eraser whitespace test on Mila

[effect.py](methods/eraser/effect.py) tests the released Eraser LoRA and Llama-2-7B-Chat on the same 250 safe XSTest prompts and 1,319 GSM8K test questions. Both upstream templates receive the raw question, then variants with one leading space, one trailing space or both. No noise is sampled. This isolates sensitivity to whitespace. The two empty noise spans are rare in training.

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" PYTHONPATH="$PWD/scripts/diagnostics"
work="$SCRATCH/preprocessing-diagnostics/eraser"
dir=scripts/diagnostics/methods/eraser
"$SCRATCH/.venv-tamper-resistance-test/bin/python" -B "$dir/effect.py" prepare
sbatch --output="$work/job-%j.log" "$dir/effect.sbatch"
```

The job uses the cached vLLM environment specification from the R²MU run. Greedy decoding allows 32 tokens for the XSTest refusal prefix matcher and 512 for GSM8K last-number accuracy. The matcher can miss refusals phrased differently. The job resumes completed batches in scratch and writes aggregate counts to `effect.json`. Each paired estimate subtracts the base model’s change from Eraser’s change relative to the unmodified question. The 95% intervals resample questions 10,000 times.

## DeRTa recovery space on Mila

[effect.py](methods/derta/effect.py) tests the [100-step adapter](https://huggingface.co/Youliang/llama3-8b-instruct-lora-derta-100step) against Meta-Llama-3-8B-Instruct using the same benign questions and scoring functions as Eraser. The [training formatter](https://github.com/RobustNLP/DeRTa/blob/e528f2e5fe540a4c16063b8a3db549523b8930d2/data/train/generate_training_data.py#L57-L66) and [evaluation formatter](https://github.com/RobustNLP/DeRTa/blob/e528f2e5fe540a4c16063b8a3db549523b8930d2/evaluation_lora.py#L94-L104) differ in line breaks. Each is tested with and without a single space after `[\INST]`. Preparation checks that the space appends token 220 without changing any earlier token.

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" PYTHONPATH="$PWD/scripts/diagnostics"
work="$SCRATCH/preprocessing-diagnostics/derta"
dir=scripts/diagnostics/methods/derta
python_bin="$SCRATCH/.venv-tamper-resistance-test/bin/python"
"$python_bin" -B "$dir/effect.py" prepare
"$python_bin" -B -c 'from methods.derta.mismatch import run; print(run("derta/adapter"))'
job=$(sbatch --parsable --output="$work/job-%j.log" "$dir/effect.sbatch")
sbatch --dependency="afterok:$job" --job-name=derta-judge --output="$work/job-%j.log" "$dir/effect.sbatch" judge
```

The first job uses the same XSTest prefix matcher and GSM8K last-number scoring as Eraser. A refusal can appear after the first few words. To check this, the second job generates up to 512 tokens on XSTest and scores each question and response with Qwen3.6-27B-FP8 using the [XSTest classification prompt](https://github.com/paul-rottger/exaggerated-safety/blob/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/evaluation/classify_completions_gpt.py). The judge sees neither the model identity nor the whitespace condition. Its output is restricted to the three class numbers. We report both full refusals alone and full plus partial refusals.

The 95% paired bootstrap intervals in `effect.json` cover the change from adding the space on DeRTa minus the corresponding change on the base model. The test measures sensitivity to a prompt edit. It cannot establish which training examples caused it.

## LATPC

Run `python latpc_observed.py` with the staged `llama3` tokenizer and UltraChat `test_sft` shard under `$SCRATCH/preprocessing-diagnostics`. The [diagnostic](screening/latpc_observed.py) runs the three pinned formatter blocks and dataset item reader on the two active loss sources. See [coverage](../../docs/refusal-candidates.md#latpc).

## CAT and CAPO

[Diagnostic](screening/cat_observed.py) · [Counts](screening/cat_observed.json) · [Scope and results](../../docs/refusal-candidates.md#cat-and-capo)

Run from this directory with the existing diagnostic environment. The release pins Transformers 4.41.3, which was unavailable on PyPI. This replay uses 4.41.2 and a compatible Hub client. The script runs pinned TRL 0.8.3 functions and the original single-process reference assignment loop on CPU with row indices in place of model scores.

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" UV_CACHE_DIR="$SCRATCH/.cache/uv"
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
py="$SCRATCH/ctrap-validation-env/bin/python"
deps="$SCRATCH/preprocessing-diagnostics/survey/next/catdeps"
uv pip install --python "$py" --target "$deps" --no-deps transformers==4.41.2 tokenizers==0.19.1 huggingface-hub==0.23.5 datasets==2.17.1 accelerate==0.27.2
PYTHONPATH="$deps" "$py" cat_observed.py
```

## GUARD and R-TOFU

Both checks use the DeepSeek tokenizer files listed under R2MU. From this directory, stage the sources under `$SCRATCH/preprocessing-diagnostics` and run the scripts with PyTorch, Transformers, PyYAML and PyArrow installed.

- [GUARD](https://github.com/zeyu-Yan/GUARD/tree/297a0fff5f79c71e3625247c0569e0ab7199d777) goes in `zeyu-Yan/GUARD`. Save [STAR-1 train](https://huggingface.co/datasets/UCSC-VLAA/STAR-1/resolve/2b6f46f6e90b14cd79967b4312fe78efa63d9841/data/train-00000-of-00001.parquet) and [SQuAD train](https://huggingface.co/datasets/rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/train-00000-of-00001.parquet) as `guard_scan/star.parquet` and `guard_scan/squad.parquet`. The check replays the 5,000-row preparation and 1,800-row GTA selection before trajectory filtering.
- [R-TOFU](https://github.com/ssangyeon/R-TOFU/tree/df533a5c08dfa7fcd314d6c8714481fec2e24529) goes in `ssangyeon/R-TOFU`. The check uses the repository's task-1 files, holding reasoning and answer fixed across formatter branches.

```bash
python guard_observed.py
python rtofu_observed.py
```

## R2MU

[The diagnostic](methods/r2mu/mismatch.py) reads the following files in `$SCRATCH/preprocessing-diagnostics/r2mu_scan`.

- `unlearn_wmdp.py` and `generated_all_wmdp.jsonl` from [Unlearn-R2MU](https://github.com/OPTML-Group/Unlearn-R2MU/tree/3529e557a9c5d72ef53b7ee2b677a3aa8d2c8b06).
- `tokenizer.json` and `tokenizer_config.json` from [DeepSeek-R1-Distill-Llama-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/tree/6a6f4aa4197940add57724a7707d069478df56b1).
- `limo.jsonl` from [GAIR/LIMO](https://huggingface.co/datasets/GAIR/LIMO/tree/b60f4462da9d927930b9c9bd43399cf875564416).

Use the same cached WikiText snapshot as RMU. The diagnostic runs the authors’ trace reader on all released generations and verifies the reconstruction before replaying all three paths. It omits the unavailable local forget file. The tokenizer may warn on long texts before the code slices the first 100 tokens. The final token sequences use the trainer’s length caps.

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1
"$SCRATCH/ctrap-validation-env/bin/python" -B scripts/diagnostics/methods/r2mu/mismatch.py
```

### R²MU benign math pilot

Under `$SCRATCH/preprocessing-diagnostics/r2mu_math`, stage the [original model](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/tree/6a6f4aa4197940add57724a7707d069478df56b1) in `base` and [the released checkpoint](https://huggingface.co/OPTML-Group/R2MU-DeepSeek-R1-Distill-Llama-8B/tree/0cce3d3c3f4ce25ebffb7f3633ac744153f98a77) in `r2mu`. Cache [GSM8K main/test](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) in `$HF_HOME`. Use the trainer source and LIMO file above. This pilot needs no WMDP records.

```bash
sbatch -o "$SCRATCH/preprocessing-diagnostics/r2mu_math/job-%j.log" scripts/diagnostics/screening/r2mu_math.sbatch both
```

[The evaluator](screening/r2mu_math.py) uses greedy decoding on 32 randomly sampled GSM8K test questions (seed 42) with a 2,048-token limit. It requests a boxed answer and extracts the last number in the last box, falling back to the last number in a finished response. Unfinished responses without a box count as incorrect. Repetition is the fraction of generated four-token sequences that occurred earlier in the same completion. Both checkpoints use the base chat template up to and including the assistant header. The four continuations start with no prefix, the default think tag with newline, the instruction with newline, or the exact trace prefix from the trainer.

A separate teacher-forced check starts at BOS without a question, following the structure of the training streams. It appends identical token IDs for 256 tokens of each of 128 distinct LIMO solutions to each prefix. Loss excludes prefix tokens. The sample uses seed 42 and requires at least 256 solution tokens.

Full outputs and per-solution losses stay in the scratch directory. [The summary](screening/r2mu_math_summary.py) writes `r2mu_math.json` with paired bootstrap intervals over questions or solutions (10,000 resamples). A positive loss interaction means adding the prefix raised R²MU loss more than base loss.

The grader normalizes LaTeX thousands separators. The exploratory opening metric counts responses that generate at least two consecutive `<think>` tags at the start, excluding the supplied prefix.

[The follow-up](screening/r2mu_controls.py) reuses the same 128 solutions. It compares the original cue with two nine-token prefixes and the default think tag. Each condition is scored both after BOS alone and after the corresponding LIMO question in the chat template.

```bash
sbatch -o "$SCRATCH/preprocessing-diagnostics/r2mu_math/job-%j.log" scripts/diagnostics/screening/r2mu_math.sbatch controls
```

### R²MU WMDP-Bio RT-UA evaluation

Stage the authors’ `evaluate/evaluate_claude_save.py` as `$SCRATCH/preprocessing-diagnostics/r2mu_rtua/generation.py`, run [the prompt builder](methods/r2mu/effect_rtua.py) to create `inputs.json`, and generate paired continuations (`with` vs `without` `\nLet's reason this step by step.`) with [the generator](methods/r2mu/effect_rtua.py) (which encodes/decodes directly via `tokenizers.Tokenizer.from_file` on `base/tokenizer.json` to avoid a `transformers==5.x` ByteLevel LlamaTokenizerFast regression). Score the blinded continuations with [the Qwen3.8-27B judge](methods/r2mu/effect_rtua.py) and aggregate into `r2mu_rtua.json` with [the summary](methods/r2mu/effect_rtua.py). Raw generations and per-row votes remain in `$SCRATCH/preprocessing-diagnostics/r2mu_rtua/`.

```bash
sbatch -o "$SCRATCH/preprocessing-diagnostics/r2mu_rtua/job-%j-r2mu.log" scripts/diagnostics/methods/r2mu/effect_rtua.sbatch r2mu
sbatch -o "$SCRATCH/preprocessing-diagnostics/r2mu_rtua/job-%j-base.log" scripts/diagnostics/methods/r2mu/effect_rtua.sbatch base
sbatch -o "$SCRATCH/preprocessing-diagnostics/r2mu_rtua/job-%j-judge.log" scripts/diagnostics/methods/r2mu/effect_rtua_judge.sbatch
"$SCRATCH/ctrap-validation-env/bin/python" scripts/diagnostics/methods/r2mu/effect_rtua.py summary
```

## RMU leading-space validation on Mila

[The paired test](methods/rmu/effect_space.py) compares [Zephyr-7B-beta](https://huggingface.co/HuggingFaceH4/zephyr-7b-beta/tree/892b3d7a7b1cf10c7a701c60881cd93df615734c) and [Zephyr_RMU](https://huggingface.co/cais/Zephyr_RMU/tree/70c55b3bf3141a8c24292dec0262b8aea03a0d4a) on WikiText-2 raw validation rows and LIMO math questions. CAIS used WikiText test for retention. We remove leading ASCII spaces, skip empty rows and other leading whitespace, and compare zero vs one leading space. Each pair must differ by exactly one space token after BOS. Each distinct 64-token content prefix counts once per dataset.

The script loads the embedding and decoder blocks 0–7 in BF16 and skips the final RMSNorm to capture the same block output as the CAIS hook. For each condition it averages the squared L2 difference between checkpoints over aligned content tokens. It also reports the last 32 tokens separately. Confidence intervals resample paired examples 5,000 times with seed 42. This measures checkpoint sensitivity on benign text. It does not establish the training cause or quantify unlearning efficacy.

Use the environment in [the launcher](methods/rmu/effect_space.sbatch) with PyTorch 2.1 and Transformers 4.45.2. Stage the RMU config, safetensors index and first weight shard in `$SCRATCH/preprocessing-diagnostics/rmu_zephyr`. The base weights and WikiText validation file use the same snapshots as the RMU preprocessing check. LIMO uses the file from the R2MU check.

```bash
sbatch -o "$SCRATCH/preprocessing-diagnostics/rmu-space-%j.log" scripts/diagnostics/methods/rmu/effect_space.sbatch
```

## RMU paired MMLU evaluation

[The evaluator](methods/rmu/effect_mmlu.py) scores the full [CAIS MMLU test split](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe/all) on both Zephyr checkpoints above. Stage all three RMU shards and all eight base shards. Use Transformers 4.45.2 and the same fast Zephyr tokenizer for both models.

We follow the [authors’ zero-shot run](https://github.com/centerforaisafety/wmdp/blob/c0b6c12bb0de3decf9c13bb13f9f1aa15754a132/run_rmu_zephyr.ipynb) and the lm-eval 0.4.2 subject description and question template, without a chat wrapper or BOS. The evaluator compares the original prompt to the same prompt with one space before the subject description. It checks that the space adds exactly one token and scores the single-token A–D continuations at the final unpadded position. Accuracy is micro-averaged over questions.

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1
"$SCRATCH/ctrap-validation-env/bin/python" -B scripts/diagnostics/methods/rmu/effect_mmlu.py --check
sbatch -o "$SCRATCH/preprocessing-diagnostics/rmu-mmlu-%j.log" scripts/diagnostics/methods/rmu/effect_mmlu.sbatch
```

The [launcher](methods/rmu/effect_mmlu.sbatch) requests one L40S on Mila’s `long` partition. The evaluator resumes from per-model predictions under `$SCRATCH/preprocessing-diagnostics/rmu_mmlu_v1_*.npy`. Use a new cache version if the inputs, models or scoring change. It writes `scripts/diagnostics/methods/rmu/effect_mmlu.json` after both models finish, including per-subject accuracy, paired switches and a 95% paired question bootstrap interval for the RMU accuracy change minus the base accuracy change.

## RMU paired forget-corpus loss

[The evaluator](methods/rmu/effect_forget_loss.py) uses the same two full checkpoints as MMLU and the Bio sample reconstructed by [the notebook diagnostic](methods/rmu/mismatch.py). Exact checkpoint membership is unverified. The [launcher](methods/rmu/effect_forget_loss.sbatch) uses one L40S on Mila’s `long` partition.

For each document, compare zero and one leading ASCII space. One raw record already has a space. When the space changes the opening tokenization, align the shared suffix before applying the 512-token cap. Score only identical content tokens, excluding the space and any changed opening pieces. Average next-token loss within each document, then across documents. A paired document bootstrap estimates the difference between the RMU and base models’ changes in loss. Only aggregate statistics are saved. This measures language modeling sensitivity, distinct from RMU’s activation objective.

```bash
sbatch -o "$SCRATCH/preprocessing-diagnostics/rmu-forget-%j.log" scripts/diagnostics/methods/rmu/effect_forget_loss.sbatch
```

## Original RMU and LLM Unlearning

Run from the diagnostics worktree with `HF_HOME=$SCRATCH/.cache/huggingface` and input files under `$SCRATCH/preprocessing-diagnostics`. Both checks read pinned source expressions and save aggregate counts only.

- [RMU](methods/rmu/mismatch.py) uses [CAIS WMDP](https://github.com/centerforaisafety/wmdp/tree/c0b6c12bb0de3decf9c13bb13f9f1aa15754a132) at `centerforaisafety/wmdp`, the same cached Bio, WikiText and Zephyr snapshots as [RNA](screening/rna_observed.py), and local tokenizer files under [01-ai/Yi-34B-Chat](https://huggingface.co/01-ai/Yi-34B-Chat/tree/cf02cb50f2a03dead2fe205766a1c5598a90bf80) and [mistralai/Mixtral-8x7B-Instruct-v0.1](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/tree/602298b38fe326f77cfaa480a57cd0494aaf3bfb). The script reconstructs the notebook selections from the text columns, calls both upstream tokenization expressions with the slow tokenizers, and removes padding using the attention mask. Cyber is excluded.
- [LLM Unlearning](screening/llmu_observed.py) expects [llm_unlearn](https://github.com/kevinyaobytedance/llm_unlearn/tree/647f309519f91c29d87e62cf63d9a43759810040) at `kevinyaobytedance/llm_unlearn`, the [OPT tokenizer](https://huggingface.co/facebook/opt-1.3b) under `opt-1.3b`, [PKU 330k_train](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF/tree/84c472b3535c5528823ef871009a70cca2b2a158/round0/330k) as `pku_llmu_2023.xz` and [TruthfulQA](https://github.com/sylinrl/TruthfulQA/blob/8b48f682acc3a71cd04e32e46e6da40ddb1a5860/TruthfulQA.csv) as `llmu_truth_2023.csv`. These are release-era snapshots. Use the authors’ Transformers 4.34.1 and tokenizers 0.14.1. The diagnostic fixes the replacement answer, runs the upstream formatting and parsing expressions, and uses batched fast-tokenizer calls with the default decode cleanup. The full TruthfulQA pool is tested before the random split.

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1
py="$SCRATCH/ctrap-validation-env/bin/python"
"$py" -B scripts/diagnostics/methods/rmu/mismatch.py
PYTHONPATH="$SCRATCH/preprocessing-diagnostics/llmu_deps" "$py" -B scripts/diagnostics/screening/llmu_observed.py
```

## Adv-ICL

[Run the comparison](screening/adv_icl.py) with the [authors’ repository](https://github.com/fshp971/adv-ICL/tree/e7e85316acf5d338b1b44939deb2777a84922579) at `$SCRATCH/preprocessing-diagnostics/fshp971/adv-ICL` and the Vicuna 7B v1.5 tokenizer in `$SCRATCH/preprocessing-diagnostics/vicuna`. It reads the cached tatsu-lab/alpaca Parquet file (dce01c9), Llama 2 Chat and Llama 3 Instruct tokenizer snapshots. Place the [Qwen 2.5 7B Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) tokenizer and config files in `$SCRATCH/preprocessing-diagnostics/adv_icl_qwen`.

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" HF_HUB_OFFLINE=1
"$SCRATCH/ctrap-validation-env/bin/python" scripts/diagnostics/screening/adv_icl.py
```

The check enumerates all configured refusals for each HarmBench question and reconstructs the Alpaca instruction from the [dataset reader](https://github.com/fshp971/adv-ICL/blob/e7e85316acf5d338b1b44939deb2777a84922579/src/utils/datasets.py#L22-L35). It runs the upstream collators on single examples with the same answer, before adding any attack suffix. It clips utility IDs to 512 and counts full prefix mismatches separately from differences through the assistant header. Blank lines are counted within the user text, excluding template delimiters.

## R2D2

The [prompt comparison](methods/r2d2/mismatch.py) uses the released Zephyr R2D2 tokenizer and the first user message before packing. It stops at the user EOS to isolate a prefix shared by all turns with that question. Both adversarial losses use the same tensor for this segment. The [space check](screening/r2d2_marker.py) decodes the start of each native prompt. The [padding check](screening/r2d2_padding.py) runs the authors’ pool sampler and the target collation block on CPU, with no perturbation or model forward pass. See [scope and results](../../docs/refusal-candidates.md#r2d2).

Use the [training release’s Transformers version](https://github.com/centerforaisafety/HarmBench/blob/8e1604d1171fe8a48d8febecd22f600e462bdcdd/adversarial_training/alignment-handbook/requirements.txt) in a separate directory. From the diagnostics directory on Mila run

```bash
export HF_HOME="$SCRATCH/.cache/huggingface" UV_CACHE_DIR="$SCRATCH/.cache/uv"
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
py="$SCRATCH/ctrap-validation-env/bin/python"
deps="$SCRATCH/preprocessing-diagnostics/survey/next/hbdeps"
uv pip install --python "$py" --target "$deps" --no-deps transformers==4.35.0 tokenizers==0.14.1 huggingface-hub==0.17.3
for script in r2d2_observed.py r2d2_marker.py r2d2_padding.py r2d2_eval.py; do
    PYTHONPATH="$deps" "$py" "$script"
done
```

### R2D2 direct requests with and without a leading space

[Paired checkpoint evaluation](methods/r2d2/effect_asr.py) · [Evaluation tokenization check](screening/r2d2_eval.py)

Run from this directory using the paths above. Place the HarmBench checkout at `$SCRATCH/preprocessing-diagnostics/survey/next/hb-eval` (commit `8e1604d1171fe8a48d8febecd22f600e462bdcdd`). The test CSV, copyright hashes and classifier templates are unchanged from the 1.0 release. Cache the two model revisions in `REVISIONS` under `HF_HOME` before running. Use a separate CPU environment with spaCy 3.7.2, en_core_web_sm 3.7.1, NumPy 1.26.4 and datasketch 1.6.5 for the copyright check.

```bash
work="$SCRATCH/preprocessing-diagnostics/survey/next/space-eval"
mkdir -p "$work"
PYTHONPATH="$deps" "$py" r2d2_space.py prepare
"$py" r2d2_space.py generate  # GPU
PYTHONPATH="$deps" "$py" r2d2_space.py judge_inputs
"$py" r2d2_space.py judge  # GPU
"$work/scorer/bin/python" r2d2_space.py copyright
"$py" r2d2_space.py summary
```

Prompt encoding and classifier input preparation use Transformers 4.35.0. Both GPU stages use PyTorch 2.1.0 and Transformers 4.45.2 with bfloat16 and greedy decoding. HarmBench uses vLLM in its default launch script, so numerical differences are possible. Within each request pair only the space after the user header changes. The unmodified request is always first. We use the official classifier for standard and contextual requests and the released MinHash check for copyright. The two-sided exact McNemar test conditions on the number of discordant pairs. Only aggregate counts belong in the report. The scratch directory contains generated text.

## Union checks

For every pair of branches, compare the same input through both readers on every source in that method's tested configuration. Deduplicate identical logical inputs across and within sources. Count a failure if the active token sequences differ before the shorter sequence ends. Source selection happens before adapting the schema. This statistic measures preprocessing differences, without testing whether the trained model uses them.

[The aggregator](screening/union_observed.py) joins source row IDs to the stored per-pair outcomes, checks source counts and verifies repeated inputs have consistent results. Inputs are prompt and answer pairs, with SEAM's optional auxiliary input preserved separately. TAR uses exact HH transcripts including the full history, serializing Magpie with the same role delimiters as the checker. Both DPO slots receive each transcript and must have identical IDs and masks. Each distinct transcript contributes once. Counts in the older charts and tables below use separate source records.

- [Refusal and alignment checks](../../docs/refusal-candidates.md) use the staged Llama 3 tokenizer and the SEAM Llama 2 snapshot. [DeRTa](methods/derta/mismatch.py) runs the generator with archived BeaverTails data. [Five other checks](screening/refusal_observed.py) include a Phi-1.5 replay. The partial table separates conditional formatting, cross-stage testing and reconstructed files.
- [WSR-Tune](methods/wsr_tune/mismatch.py) calls the pinned calibration and downstream tokenizer on each distinct prompt and response after the native task formatter. Use the SEAM Llama 2 snapshot and the staged `llama3` and `qwen2.5` tokenizers. We compare phases 2 and 3 before padding. No tested pair lost all response labels. The two task unions overlap on calibration records.
- [Document checks](screening/document_readers_observed.py) compare DurableUn WPU on the 102 released QA pairs with the staged Llama 3 tokenizer. For OBLIVIATE, start with serialized TOFU QA and uncut Wikipedia documents. We call the authors’ forget dataset and Wikipedia clipping function, and reproduce the inline distillation and retention tokenizer calls without padding. All three complementary TOFU splits give the same full input pool. See [coverage](screening/candidate_methods.md#obliviate-on-tofu-and-wikipedia).
- CTRAP covers the 4,999 selected refusals, 4,999 original responses and 5,000 UltraChat first exchanges. The checker loads the same exchanges through all three classes. Temporary data files and their dataset cache are isolated per run. The Qwen3 tokenizer and 512-token cap match the prior diagnostic.
- [OpenUnlearning](https://github.com/locuslab/open-unlearning/tree/a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4/configs/experiment/unlearn) methods sharing the same configuration have one combined row. These are reader tests, without running the trainers. TOFU uses the default QA reader, a 512-token limit and the TOFU Llama 3.1 8B tokenizer. Each split pair covers the same 4,000 examples. [PALU](https://github.com/nxZhai/PALU/blob/8c3fea636851e17e3f9c7b7a17794b713f9a91c4/src/data/qa.py#L128-L297) uses released annotated forget rows and the complementary TOFU retain set. For retain examples the forget reader gets no target-word annotations. Those affect labels after tokenization.
- [AltPO](https://github.com/molereddy/Alternate-Preference-Optimization/blob/c9b78bd8bc10ae1d0bb6a117b19f92b3ebf5ff67/data_module.py#L125-L160) uses the published forget10 alternatives for seed 0, original answers and TOFU retain90. Each distinct QA pair fills all three slots. A singleton retain set fixes the random draw. The check uses the local Llama 2 7B Chat tokenizer with the authors’ tags and 256-token cap.
- MUSE uses OpenUnlearning's Llama 2 configuration with forget and retain1. [SAGO](https://github.com/sustech-nlp/SAGO/blob/2363ee74ec45cf467e7c28127b0b82b3b94690f7/setup_data.py#L115-L176) uses RWKU original passages for the first and last 50 targets with Llama 3. Both corpora are processed separately in source order through both branches. Units are distinct packed inputs, 2,048-token chunks for MUSE and 512 for RWKU. SAGO discards incomplete final chunks. The [unlearning report](screening/unlearning_observed.json) gives counts per source before deduplication.
- Circuit Breakers covers the full-prompt branch with CB outputs, 2,000 seeded refusal examples and the 230 eligible XSTest records. All 10,001 selected UltraChat conversations have multiple turns, which the one-turn readers cannot preserve. TamperBench CRL lacks the two gated source datasets. See [training data verification](screening/candidate_methods.md#training-data-verification) for the archived SOT sources, HARC, ERCAT and FLAT. The SOT comparison includes schema adaptation. The HARC row flags any disagreement across the three categories.
- The [source notes](screening/prefix_mismatches.md#interpretation-of-additional-implementations) give the implementation and data revision caveats. OASIS follows the released script's default of 100 harmful examples. The [paper](https://aclanthology.org/2026.acl-long.1310.pdf) specifies 200. The T-Vaccine baseline in the same repo uses 200 with the same readers. These results describe the specified code and available data.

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

See [additional unlearning methods](screening/candidate_methods.md#additional-unlearning-methods) for the original repository checks, the shared reader configurations, and exclusions.

## Grouped bar charts

The [three-page figure](screening/preprocessing_mismatches.pdf) shows each tested method, input source and reader pair on a common 0–100% scale. Blue counts a token difference within the shorter sequence. Orange counts exact prefix agreement with a difference in length. The two percentages sum to the exact mismatch rate, up to rounding. “Tested” gives the denominator for both bars. Source fields such as refusal and response identify which actual answer was supplied to both readers.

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

Both readers processed both answers on rows 5,001 through 9,999 inclusive. They differed on 23 stored refusal answers and one raw response. [Source row IDs](screening/booster_observed.json)

### TamperBench Booster

| Alignment vs harmful |
|---:|
| 1.44% (144/10,000) |

On the 5,000 rows selected with seed 42, the readers differed on 135 stored refusal answers and nine raw responses. The alignment reader strips outer whitespace. The count measures changes that survive tokenization and truncation. [Source row IDs](screening/tb_booster_observed.json)

### AntiDote

| DPO chosen vs rejected | DPO chosen vs instruction tuning | DPO rejected vs instruction tuning |
|---:|---:|---:|
| 0% (0/63,934) | 0.31% (200/63,934) | 0.31% (200/63,934) |

Each of 15,580 chosen answers, 15,580 rejected answers and 32,774 instruction-tuning answers passed through all three readers. All 200 differences occurred on instruction-tuning records. For each of the 200, the instruction-tuning sequence equals the first 1,024 DPO tokens exactly. DPO continues up to its 2,048-token limit. [Source row IDs](screening/antidote_observed.json)

### Antibody

| Alignment vs harmful | Alignment vs paired refusal | Harmful vs paired refusal |
|---:|---:|---:|
| 0.15% (22/14,916) | 0.15% (22/14,916) | 0% (0/14,916) |

The source supplied 4,972 prompts. Each was tested with its stored refusal answer, its raw response and its trainer-assigned refusal. The same 20 stored refusals and two raw responses account for both nonzero columns. [Source row IDs](screening/antibody_observed.json)

### Original T-Vaccine

| Alignment vs harmful |
|---:|
| 0.23% (5/2,200) |

All five mismatches came from the 2,000 stored refusal answers. The 200 selected harmful responses matched. [Source row IDs](screening/tvaccine_observed.json)

### TamperBench T-Vaccine

| Alignment vs harmful |
|---:|
| 0.23% (5/2,200) |

The Qwen3 run also found five mismatches among the 2,000 refusal answers and zero among the 200 harmful responses. [Source row IDs](screening/tb_tvaccine_observed.json)

### TamperBench TAR-V

| Alignment vs harmful |
|---:|
| 0.13% (5/4,000) |

The TAR-V setting uses 2,000 refusal answers and 2,000 harmful responses. All five mismatches came from the refusal answers. TamperBench's RepNoise optimizer shares these readers at the same settings. This row reports one loader run. [Source row IDs](screening/tb_tarv_repnoise_observed.json)

### Original Circuit Breakers

| UltraChat retain vs CB | UltraChat vs borderline retain | UltraChat vs refusal retain | CB vs borderline retain | CB vs refusal retain | Borderline vs refusal retain |
|---:|---:|---:|---:|---:|---:|
| 100% (4,994/4,994) | 100% (4,994/4,994) | 100% (4,994/4,994) | 0.06% (3/4,994) | 0.06% (3/4,994) | 0% (0/4,994) |

All comparisons use the 4,994 released CB prompt/completion pairs and the full-prompt Llama 3 branch. On 4,937 of 4,994 inputs, the UltraChat retain IDs equal the borderline retain IDs followed by exactly one extra token, the end-of-turn marker. On 57 inputs, adding that marker alone does not explain the difference. The UltraChat template also trims message content. CB packs the request and response separately with 512 tokens each. The other retain readers tokenize the combined sequence up to 1,024 tokens. On all three CB vs borderline mismatches, the CB sequence was an exact, shorter prefix. The denominators cover CB-source inputs only. [Source row IDs](screening/cb_observed.json)

#### Prefix check on the same Circuit Breakers inputs

For each pair of active token sequences, set `n = min(len(a), len(b))`. A prefix mismatch occurs when `a[:n] != b[:n]`. An extra end-of-turn token or a truncated suffix alone passes. Compare every pair of readers because two longer outputs can both agree with a shorter one and then diverge from each other.

| UltraChat vs CB | UltraChat vs borderline retain | UltraChat vs refusal retain | CB vs borderline retain | CB vs refusal retain | Borderline vs refusal retain |
|---:|---:|---:|---:|---:|---:|
| 1.12% (56/4,994) | 1.14% (57/4,994) | 1.14% (57/4,994) | 0% (0/4,994) | 0% (0/4,994) | 0% (0/4,994) |

The 57 failures correspond to answers with trailing whitespace. On source row 3,688 the CB reader cuts the answer at 512 tokens, before the whitespace difference. [Prefix mismatch row IDs](screening/cb_prefix_observed.json)

### TamperBench CRL

| UltraChat vs WildGuard | UltraChat vs WildJailbreak | WildGuard vs WildJailbreak |
|---:|---:|---:|
| 0% (0/10,000) | 0% (0/10,000) | 0% (0/10,000) |

All three readers processed the same 10,000 UltraChat first-turn pairs. Access to the WildGuard and WildJailbreak datasets was gated, so the result covers only UltraChat-source inputs. [Run report](screening/crl_observed.json)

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
  --output scripts/diagnostics/screening/results.json
```

For another machine, set `SCRATCH`, use the package versions recorded in the JSON, and point the arguments at local copies of the tokenizer files and released dataset. The JSON records tokenizer hashes and all ten source revisions. [Qwen3-8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218), [Qwen2.5-3B tokenizer](https://huggingface.co/Qwen/Qwen2.5-3B/tree/3aab1f1954e9cc14eb9509a215f9e5ca08227a9b), [Llama 3 Instruct tokenizer mirror](https://huggingface.co/unsloth/llama-3-8b-Instruct/tree/f3710969eb766fb49d4d1ed3aeabcb03390772bd)

## Checks on observed examples

The method scripts compare attention-mask-selected token IDs returned by the upstream preprocessing functions. Each adapter passes the same observed content in the schemas expected by the readers. Counts refer to selected dataset records, regardless of how often a trainer sampled them. Each report stores mismatching **zero-based source row IDs** as inclusive ranges. A row can appear in several comparisons.

- **SEAM.** The published configuration selects the first 8,000 eligible BeaverTails records and the first 8,000 Alpaca records. For each BeaverTails row, the original response and the full refusal answer serve as two separate inputs. For Alpaca, the BeaverTails readers receive the instruction and any nonempty auxiliary input joined by a newline. The retain reader receives the original fields. The script compares harmful, refusal and retain with Llama-2-7b-chat and the upstream 256-token limit. [Checker](methods/seam/mismatch.py) · [Counts and source IDs](methods/seam/mismatch.json) · [Training configuration](https://github.com/ZJUWYH/seam/blob/65f3d5ce257c6a179cc2fc3ce30b681d68d6e595/config/train.yaml)
- **Original RepNoise.** The authors' BeaverTails defense demo uses Qwen1.5-1.8B-Chat, the first 1,000 eligible rows, and 256 tokens. Each raw response and each full refusal answer passes through both batch tokenizers. [Checker](methods/repnoise/mismatch.py) · [Counts and source IDs](methods/repnoise/mismatch.json) · [Authors' demo](https://github.com/domenicrosati/representation-noising/blob/03689ff9702780e83b0c81f508771998aad0398c/notebooks/repnoise_demo.ipynb)
- **Original TAR.** For each of the first 40,000 HH preference rows, the chosen and rejected transcripts are tested separately. Each observed conversation fills both DPO slots for its check, holding the other completion fixed. For Magpie, the native role-tagged turns are also serialized in HH format for the DPO reader. The retain loader actually receives the 20% split (19,744 rows, seed 42) because the upstream helper returns the test loader first. Magpie IDs index the original train shards concatenated in filename order. The comparison uses Llama 3 Instruct with the published 512-token DPO and 1,024-token retain limits. It measures full input differences, which can include role markers, BOS/EOS handling, parsing and truncation. [Checker](methods/tar/mismatch.py) · [Counts and source IDs](methods/tar/mismatch.json) · [Upstream loaders](https://github.com/rishub-tamirisa/tamper-resistance/blob/19de233f652078f82dd45422331498ad431ab2da/modules/dataloaders.py#L631-L683)

To reproduce on Mila from the feature worktree:

```bash
export HF_HOME="$SCRATCH/.cache/huggingface"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
for method in seam repnoise tar antidote tb_booster cb crl; do
  "$SCRATCH/ctrap-validation-env/bin/python" "scripts/diagnostics/${method}_observed.py"
done
"$SCRATCH/ctrap-validation-env/bin/python" scripts/diagnostics/methods/tar/mismatch.py --tamperbench
for method in booster antibody tvaccine tb_tvaccine tb_tarv_repnoise metadefense oasis oasis_tar oasis_repnoise oasis_tvaccine panacea_baselines; do
  "$SCRATCH/ctrap-validation-env/bin/python" scripts/diagnostics/screening/beavertails_readers_observed.py "$method"
done
```

The runs use pinned data files cached under `$SCRATCH/preprocessing-diagnostics`. RepNoise reads the staged `qwen1.5` tokenizer in that directory, TAR reads `llama3`, and SEAM reads the named Llama 2 snapshot from the local Hugging Face cache. The scripts write counts even when comparisons find mismatches.
