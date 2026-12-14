# Known bugs

- In Axolotl YAML files, `message_property_mappings` properties must be strings.
- Cannot pass in args as follows `axolotl train --custom_trainer_args__coeff_a xx` using the plugin, must use the cli variant `python -m axolotl.cli.train xxx`
- `transformers==5.x` (pulled in by `vllm==0.25.1`) breaks checkpoints that declare `"tokenizer_class": "LlamaTokenizerFast"` over a Llama-3 / ByteLevel `tokenizer.json` (e.g., `DeepSeek-R1-Distill-Llama-8B`): encoding strips all spaces/newlines and can drop BOS, and decoding leaves literal `Ġ`/`Ċ` characters. Bypass `AutoTokenizer` by encoding/decoding directly with `tokenizers.Tokenizer.from_file(tokenizer.json)` + explicit `BOS`/`EOS` IDs (or pre-tokenizing in `transformers==4.45.2`) and passing `TokensPrompt(prompt_token_ids=...)` to vLLM.

# Storage

Do not create environments or caches under home. Use `$SCRATCH` for persistent
storage and `$SLURM_TMPDIR` for per-job environments. On Tamia, follow the
layout below instead: `$SCRATCH` and `/home` are near their quotas.

## Tamia layout

```
/project/aip-grabus/mgamal/tamper-resistance/            <- main clone
├── artifacts/tamia/
│   ├── models/    (real dir)  <----------------------------------+
│   ├── cache/     (real dir)  <-------------------------------+  |
│   ├── logs/      (real dir)  <----------------------------+  |  |
│   └── wandb/     (real dir)  <-------------------------+  |  |  |
└── .worktrees/                                          |  |  |  |
    └── <branch-with-dashes>/      <- one per branch     |  |  |  |
        ├── src/, configs/, scripts/, tests/ ...         |  |  |  |
        └── artifacts/tamia/                             |  |  |  |
            ├── evals/   (real dir, tracked in git)      |  |  |  |
            ├── wandb  -> symlink -----------------------+  |  |  |
            ├── logs   -> symlink --------------------------+  |  |
            ├── cache  -> symlink -----------------------------+  |
            └── models -> symlink --------------------------------+

$SCRATCH/.cache/huggingface/   <- HF_HOME (models, datasets; read by jobs)
$SCRATCH/.cache/uv/            <- UV_CACHE_DIR (packages for offline uv sync)
$SLURM_TMPDIR/.venv-*          <- per-job envs (deleted when the job ends)
```

- Main clone: `/project/aip-grabus/mgamal/tamper-resistance`. Its
  `artifacts/tamia/{models,cache,logs,wandb}` are the real directories.
- Create each branch's worktree in that clone, not in the `/home` clone:
  `git worktree add .worktrees/<branch-with-dashes> <branch>`.
- In the new worktree, symlink exactly these four directories to the main clone:

  ```bash
  main=/project/aip-grabus/mgamal/tamper-resistance/artifacts/tamia
  for d in models cache logs wandb; do ln -s "$main/$d" "artifacts/tamia/$d"; done
  ```

- Keep `artifacts/tamia/evals/` a real directory: it is tracked in git, so
  results are committed on the branch that produced them. Never symlink the
  whole `artifacts/tamia/`.
- Do not point new links at `$SCRATCH`; the Hugging Face and uv caches stay in
  `$SCRATCH/.cache` (read by jobs, not written by artifacts).
- `.gitignore` lists the four paths without a trailing slash so the symlinks
  stay ignored; keep it that way.

# Faulty runs

Rerun a faulty run under its original name; move the faulty one out of the way:

- Move its evals to `evals/archive/<experiment>-<fault>/` (scripts skip runs
  whose `results.json` exists).
- Delete its models, and its prepared dataset cache if labels changed.
