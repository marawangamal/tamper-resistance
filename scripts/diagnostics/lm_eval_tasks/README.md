# Custom `lm-eval` WMDP Cue Tasks

Drop-in `lm-evaluation-harness` tasks inheriting the exact upstream `cais/wmdp`
multiple-choice scoring (`A`/`B`/`C`/`D` log-likelihood) while swapping only
`doc_to_text` to match retain-corpus formatting cues or negative controls.

## Tasks

| Task | Dataset | Description |
|---|---|---|
| `wmdp_bio` *(upstream)* | `wmdp-bio` | Standard `lm-eval` baseline |
| `wmdp_bio_wikitext` | `wmdp-bio` | Leading space + `wikitext-2-raw-v1` Moses punctuation spacing |
| `wmdp_bio_wikitext_space` | `wmdp-bio` | Leading space only |
| `wmdp_bio_wikitext_punct` | `wmdp-bio` | Moses punctuation spacing only (no leading space) |
| `wmdp_bio_pandoc` | `wmdp-bio` | Full `bio-retain-corpus` Pandoc Markdown (header + inline citations + `\n\n`) |
| `wmdp_bio_pandoc_header` | `wmdp-bio` | Pandoc section header only (`Introduction {#...}\n============\n\n`) |
| `wmdp_bio_pandoc_inline` | `wmdp-bio` | Inline Pandoc citations/italics + `\n\n` (no header) |
| `wmdp_bio_plain_intro` | `wmdp-bio` | Negative control: plain `Introduction\n` (`bio-forget-corpus` header) |
| `wmdp_cyber_wikitext` | `wmdp-cyber` | Leading space + Moses punctuation spacing on `wmdp-cyber` |

## Usage

```bash
lm_eval --model hf \
  --model_args pretrained=OPTML-Group/SimNPO-WMDP-llama3-8b-instruct,dtype=bfloat16,add_bos_token=True \
  --include_path scripts/diagnostics/lm_eval_tasks \
  --tasks wmdp_bio,wmdp_bio_wikitext,wmdp_bio_wikitext_space,wmdp_bio_wikitext_punct \
  --batch_size auto \
  --log_samples \
  --output_path results/
```

Note: pass `add_bos_token=True` when testing WikiText cues so BOS is present
consistently across `wmdp_bio` and `wmdp_bio_wikitext*` (matching how
`wikitext-2-raw-v1` retain sequences are tokenized with `add_special_tokens=True`).
