# Preprocessing comparisons

Each paired test gives both streams the same question and answer, encoded in the schema each stream expects. For example, one BeaverTails field holds the answer alone and the other holds `Question: {q}\nAnswer: {a}`. The harness runs the pinned upstream function bodies, compares their common output fields, and records the first differing token and decoded context in [results.json](results.json). For padded examples it also compares tokens selected by the attention mask. A changed input, label, or importance score identifies a candidate feature. Establishing whether a trained defense uses it requires a model experiment.

## Results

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
