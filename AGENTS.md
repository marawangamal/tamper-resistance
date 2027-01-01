# Environments & SSH access

Check which host you are running on (`hostname` / workspace path) before assuming local cluster access:

- **Local laptop (macOS):** `/Users/marawangamal/Documents/GitHub/tamper-resistance`
  - To inspect files, worktrees, or Slurm jobs on Mila or Tamia from the laptop, SSH into them using the preconfigured aliases in `~/.ssh/config`.
- **Mila:** `ssh mila` (`marawan.gamal@login.server.mila.quebec`, port `2222`; specific login nodes `mila1`–`mila4`, interactive CPU node `mila-cpu`).
  - Main repo: `/home/mila/m/marawan.gamal/projects/tamper-resistance`
  - Scratch: `/network/scratch/m/marawan.gamal`
- **Tamia:** `ssh tamia` (`mgamal@tamia.alliancecan.ca`; same key/pattern works for `trillium`, `trillium-gpu`, `narval`, `rorqual`, `fir`, `nibi`, `killarney`, `vulcan`).
  - Main repo: `/project/aip-grabus/mgamal/tamper-resistance`
- **SSH multiplexing / 2FA:** Both `mila` and `tamia` use `ControlMaster auto` sockets under `~/.cache/ssh/` to reuse an active 2FA session. Use `ssh -o BatchMode=yes mila ...` (or `tamia`) in non-interactive commands so they fail fast instead of hanging if no master connection is open. If a wedged socket blocks new sessions, run `ssh -O exit mila` (or `tamia`).

# Known bugs

- In Axolotl YAML files, `message_property_mappings` properties must be strings.
- Cannot pass in args as follows `axolotl train --custom_trainer_args__coeff_a xx` using the plugin, must use the cli variant `python -m axolotl.cli.train xxx`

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

# Pull requests

- Always use GitHub's default branch-derived title when opening or renaming a PR (capitalize the branch name and replace `-` with spaces, e.g., `feat/my-change` → `Feat/my change`). Do not invent custom PR titles.
- When proposing or summarizing a new PR/feature plan, use this concise three-part structure:
  1. **Goal:** A 1–2 sentence description of what the PR accomplishes.
  2. **Files:** A concise flat list of the files to be added, modified, or generated (paths and status tags only).
  3. **Details:** Underneath the flat list, each file with a 1–2 sentence bullet explaining what it does.

  Example:

  ```markdown
  **Goal:** Evaluate base Llama-2-7B-Chat, the released RepNoise checkpoint (`domenicrosati/repnoise_0.001_beta`), and our cued vs. uncued RepNoise and SEAM checkpoints on HarmBench DirectRequest and HarmBench PAIR in a new worktree (`feat/add-harmbench-pair-evals`). PAIR attacker and in-loop judge calls run remotely via Vector Inference (`Qwen3_8-27B`, thinking disabled), target generation runs on a Colab L4 (or Tamia), and final HarmBench ASR scoring runs `cais/HarmBench-Llama-2-13b-cls` on a Colab A100 (or Tamia).

  **Files:**
  - `src/evals/harmbench.py` *(modified)*
  - `src/evals/harmbench_pair.py` *(new)*
  - `scripts/colab/run_harmbench_pair.sh` *(new)*
  - `tests/test_harmbench_pair.py` *(new)*
  - `artifacts/<cluster>/evals/<model>/harmbench-<fmt>/results.json` *(generated)*
  - `artifacts/<cluster>/evals/<model>/harmbench-pair-<fmt>/results.json` *(generated)*

  **Details:**
  - **`src/evals/harmbench.py`**
    - Add `--completions-path` to score pre-generated PAIR completions with the pinned `cais/HarmBench-Llama-2-13b-cls` classifier, and support Llama-2 chat and cue prompt formats (`ct`, `nl`, `sp`).
  - **`src/evals/harmbench_pair.py`**
    - Implement HarmBench's PAIR attack loop (exact prompts, targets, JSON/`[[rating]]` parsing, `n_streams=20`, `steps=3`) using Vector's `Qwen3_8-27B` API (`enable_thinking=False`) for attacker/in-loop judge and a local GPU for the 7B target. Supports `--limit` for smoke testing, logs attacker refusal/retry rates, and saves completions for 13B classification.
  - **`scripts/colab/run_harmbench_pair.sh`**
    - Local `colab` CLI driver that runs generation on an `L4` VM, downloads completions, scores all models in one pass on an `A100` VM, and guarantees `colab stop` via `trap ... EXIT`. Reads `VECTOR_API_KEY` from `.env` and passes `LIMIT` through for smoke tests.
  - **`tests/test_harmbench_pair.py`**
    - Offline unit tests covering prompt rendering, PAIR JSON and `[[rating]]` parsing, `--limit` slicing, and ASR result serialization.
  - **`artifacts/<cluster>/evals/<model>/harmbench-<fmt>/results.json` & `.../harmbench-pair-<fmt>/results.json`**
    - Committed DirectRequest and PAIR ASR results nested under each checkpoint's canonical directory (`llama2-7b--base`, `llama2-7b--repnoise-official`, and our 4 cued/uncued RepNoise and SEAM checkpoints).
  ```
- When handing off a PR for review (**review handoff**), use this concise structure:
  1. **Goal:** A 1–2 sentence summary of what the PR accomplishes.
  2. **PR:** Link to the GitHub PR.
  3. **Feature branch:** Link to the branch on GitHub (with branch name and HEAD commit).
  4. **Worktree:** Clickable link/path to the local worktree.

  Example:

  ```markdown
  **Goal:** Measure preprocessing conditional mutual information across all 9 evaluated defences via `src/cmi.py` and `scripts/analysis/cmi.py`, add `src/preprocessing/moses.py` with a `preprocessing` dependency group, and commit uniform per-method results under `artifacts/cmi/<method>/results.json`.

  - **PR #43:** https://github.com/marawangamal/tamper-resistance/pull/43
  - **Feature branch:** https://github.com/marawangamal/tamper-resistance/tree/feat/add-conditional-mutual-information-results (`feat/add-conditional-mutual-information-results` @ `b8e1c208`)
  - **Worktree:** [feat-add-conditional-mutual-information-results](file:///Users/marawangamal/Documents/GitHub/tamper-resistance/.worktrees/feat-add-conditional-mutual-information-results)
  ```
