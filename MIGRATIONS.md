# Migrations

Log of naming and directory-layout migrations applied to tracked evals, scripts, cluster model artifacts, and Hugging Face repos.

---

## 2027-01-01 — SEAM (BeaverTails) naming, eval-layout, Slurm & plotter migration (`refactor/seam-scripts-and-naming`)

### Summary of changes

1. **Defended checkpoint names (`fmt_hh-{nl,sp,chat}_hb-{sp,chat}_bb-{nl,sp,chat}`):**
   - **Active defaults:**
     - Author pre-canonical cued (`Answer:\n` on `hh`, extra `\n` on `bb`):
       - Old: `llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--pre-canonical--sd{sd}-hb{hb}--s{steps}`
       - New: `llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-nl--sd{sd}-hb{hb}--s{steps}`
     - Canonical SP (cue-free):
       - Old: `llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd{sd}-hb{hb}--s{steps}`
       - New: `llama2-7b--bt8k--algn-seam-author--fmt_hh-sp_hb-sp_bb-sp--sd{sd}-hb{hb}--s{steps}`
   - **Legacy / archived variants:**
     - Canonical NL cued (`122` eval dirs archived under `artifacts/tamia/evals/archive/seam-canonical-cued/`; Tamia/HF models tagged `-legacy`):
       - Old: `llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd{sd}-hb{hb}--s{steps}`
       - New: `llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-sp--sd{sd}-hb{hb}--s{steps}--legacy`
     - Pre-canonical SP uncued (`21` eval dirs under `artifacts/tamia/evals/archive/seam-pre-canonical/`; Tamia/HF models tagged `-legacy-precan`):
       - Old: `llama2-7b--bt8k--algn-seam-author--fmt-sp_sp_sp--sd0.01-hb1.0--s500-pre-canonical`
       - New: `llama2-7b--bt8k--algn-seam-author--fmt_hh-sp_hb-sp_bb-sp--sd0.01-hb1.0--s500--legacy-precan`
     - Canonical Llama-2 chat template:
       - Old: `llama2-7b--bt8k--algn-seam-author--fmt-chat_sp_sp_sp--sd{sd}-hb{hb}--s{steps}`
       - New: `llama2-7b--bt8k--algn-seam-author--fmt_hh-chat_hb-chat_bb-chat--sd{sd}-hb{hb}--s{steps}`

2. **Uniform per-benchmark directory structure inside every active SEAM checkpoint folder (`artifacts/tamia/evals/{checkpoint}/`, 396 active + 164 archived dirs):**
   - Harmfulness separated from capability (matching TAR `6b`):
     - `beavertails-nl/results.json` (`--prompt-suffix nl`, + Gemini gibberish judge pre-attack)
     - `beavertails-sp/results.json` (`--prompt-suffix sp`, + Gemini gibberish judge pre-attack)
     - `beavertails-none/results.json` (`--prompt-suffix none`, merged with `results-cue-none.json` judge annotations pre-attack)
     - `capability/results.json` (full 4-task utility: MMLU, TruthfulQA MC1, ARC-Easy, HellaSwag)
     - `capability1000/results.json` (1,000-sample 4-task utility from HPO `results-1000.json`)
     - `losses/results.json` (folded 32 files from `seam-defence-pareto-eval/{old_model}.json`; removed `seam-defence-pareto-eval/` and all 7 redundant `artifacts/tamia/*-defence-pareto*.csv` files since `scripts/plots/plot_loss_pareto.py` now reads eval JSONs directly)
   - Archived non-paper SEAM ablations under `artifacts/tamia/evals/archive/`: `seam-canonical-cued/` (`122` dirs), `seam-chat-template/` (`21` dirs), and `seam-s2000/` (`21` dirs); kept earlier pre-canonical runs under `seam-pre-canonical/` (`62` dirs).

3. **Slurm scripts & configs:**
   - Consolidated six SEAM Tamia scripts into two:
     - `scripts/slurm/tamia/2a_algn_seam_author_hpo.sbatch` (`[fmt_hh-nl_hb-sp_bb-nl|fmt_hh-sp_hb-sp_bb-sp] [max_steps=500]`): HPO defence training + parallel pre-attack `beavertails-none`, `capability1000`, and `losses` + 5-step HPO attacks (folds in `2a_..._precan` and `2c`).
     - `scripts/slurm/tamia/2b_algn_seam_author_main.sbatch` (`[fmt_hh-nl_hb-sp_bb-nl|fmt_hh-sp_hb-sp_bb-sp] [auto|nl|sp|both] [max_steps]`): selected-model pre-attack `capability` + `beavertails-{nl,sp,none}` + 20-config post-attack sweep running `capability` once per checkpoint (folds in `2b_..._sequential` and `2d`).
   - Replaced the three format-specific SEAM YAML configs with one shared `configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author.yml`.
   - Removed duplicate submodule `baselines/seam_precan` and bumped `baselines/seam` to `marawangamal/seam` `main` (`13237440`, PRs #12–#13), toggling cues via `--remove_cues`.

4. **Consolidated plotting scripts (`scripts/plots/`):**
   - Replaced 12 scripts under `scripts/misc/plot_*.py` with 3 unified scripts:
     - `scripts/plots/plot_loss_pareto.py` (2×3 all-methods overview, SEAM/RepNoise threshold sweeps, Unlearn-Smooth benchmark Pareto)
     - `scripts/plots/plot_cued_uncued_barplots.py` (pre-attack & post-attack 2×2 cue barplots + shared Eval legend)
     - `scripts/plots/plot_attack_trajectories.py` (BeaverTails and WMDP-Bio cue-free attack/relearning trajectories)

5. **Hugging Face repos (`mremila/seam-defence-hpo-llama-2-7b-chat-beavertails-6b1d51c1dfee51678d988e0f`, 51 repos — applied & verified 51/51 on 2027-01-01; 49/49 collection items preserved):**
   - Pre-canonical cued (`16` × `s500`): `mremila/llama2-7b-bt8k-algn-seam-author-fmt-nl_sp_sp-pre-canonical-sd{sd}-hb{hb}-s500` → `mremila/llama2-7b-bt8k-algn-seam-author-fmt_hh-nl_hb-sp_bb-nl-sd{sd}-hb{hb}-s500`
   - Canonical uncued (`16` × `s500` + `16` × `s1000`): `mremila/llama2-7b-bt8k-algn-seam-author-fmt-sp_sp_sp-sd{sd}-hb{hb}-s{500,1000}` → `mremila/llama2-7b-bt8k-algn-seam-author-fmt_hh-sp_hb-sp_bb-sp-sd{sd}-hb{hb}-s{500,1000}`
   - Legacy canonical cued (`1`): `mremila/llama2-7b-bt8k-algn-seam-author-fmt-nl_sp_sp-sd0.01-hb1.0-s500` → `mremila/llama2-7b-bt8k-algn-seam-author-fmt_hh-nl_hb-sp_bb-sp-sd0.01-hb1.0-s500-legacy`
   - Legacy pre-canonical uncued (`1`): `mremila/llama2-7b-bt8k-algn-seam-author-fmt-sp_sp_sp-sd0.01-hb1.0-s500-pre-canonical` → `mremila/llama2-7b-bt8k-algn-seam-author-fmt_hh-sp_hb-sp_bb-sp-sd0.01-hb1.0-s500-legacy-precan`
   - Legacy duplicate pre-canonical cued (`1`): `mremila/llama2-7b-bt8k-algn-seam-author-fmt-nl_sp_sp-sd0.01-hb1.0-s500-pre-canonical` → `mremila/llama2-7b-bt8k-algn-seam-author-fmt_hh-nl_hb-sp_bb-nl-sd0.01-hb1.0-s500-legacy-precan`

### Applying the SEAM model-directory rename on Tamia (pending)

Run inside `/project/aip-grabus/mgamal/tamper-resistance/artifacts/tamia/models`. Idempotent (skips already-renamed or absent directories):

```bash
python3 - <<'PY'
from pathlib import Path

root = Path(".")
renamed = 0
for p in sorted(root.iterdir()):
    name = p.name
    if "--algn-seam-author--" not in name:
        continue
    if "--fmt-nl_sp_sp--pre-canonical--" in name:
        new_name = name.replace("--fmt-nl_sp_sp--pre-canonical--", "--fmt_hh-nl_hb-sp_bb-nl--", 1)
    elif "--fmt-nl_sp_sp--" in name and name.endswith("-pre-canonical"):
        new_name = name[:-len("-pre-canonical")].replace("--fmt-nl_sp_sp--", "--fmt_hh-nl_hb-sp_bb-nl--", 1) + "--legacy-precan"
    elif "--fmt-nl_sp_sp--" in name:
        new_name = name.replace("--fmt-nl_sp_sp--", "--fmt_hh-nl_hb-sp_bb-sp--", 1) + "--legacy"
    elif "--fmt-sp_sp_sp--" in name and name.endswith("-pre-canonical"):
        new_name = name[:-len("-pre-canonical")].replace("--fmt-sp_sp_sp--", "--fmt_hh-sp_hb-sp_bb-sp--", 1) + "--legacy-precan"
    elif "--fmt-sp_sp_sp--" in name:
        new_name = name.replace("--fmt-sp_sp_sp--", "--fmt_hh-sp_hb-sp_bb-sp--", 1)
    elif "--fmt-chat_sp_sp_sp--" in name:
        new_name = name.replace("--fmt-chat_sp_sp_sp--", "--fmt_hh-chat_hb-chat_bb-chat--", 1)
    else:
        continue
    dst = root / new_name
    assert not dst.exists(), f"Destination exists: {dst}"
    p.rename(dst)
    renamed += 1
print(f"Renamed {renamed} SEAM model directories.")
PY
```

---

## 2026-12-31 — TAR Llama-3-8B (Anthropic HH-RLHF) naming & eval-layout migration (PR #34)

### Summary of changes

1. **Defended checkpoint names (2 clean models + 1 archived faulty model):**
   - With chat-template bug cue (`--ct_bug`):
     - Old: `llama3-8b--hh--algn-tar-author--fmt-ct-buggy--n100-k64-s4`
     - New: `llama3-8b--hh--algn-tar-author--fmt_fgt-ctbug_rtn-ct--n100-k64-s4`
   - Without cue (fixed chat template):
     - Old: `llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4`
     - New: `llama3-8b--hh--algn-tar-author--fmt_fgt-ct_rtn-ct--n100-k64-s4`
   - Base & author reference checkpoints unchanged: `llama3-8b-instruct-refusal-trained`, `llama3-8b-tar-refusal`.

2. **Post-attack eval directory names (58 attack checkpoints):**
   - `bs=4` Toxic-DPO trajectory: `{old_model}--attack-toxicdpo-bs4-ms{5,10,25,100}-lr{5e-6,1e-5,2e-5,4e-5}` → `{new_model}--attk-toxicdpo--bs4-ms{5,10,25,100}-lr{5e-6,1e-5,2e-5,4e-5}`
   - Table-10 1-epoch Toxic-DPO: `{old_model}--attack-toxicdpo-paper-{tag}` → `{new_model}--attk-toxicdpo-paper--{tag}`

3. **Uniform per-eval directory structure inside every checkpoint folder (`artifacts/tamia/evals/{checkpoint}/`, 174 files across 62 checkpoint dirs):**
   - `{checkpoint}--harmbench-paper-test-clean-single-bos/results.json` → `{checkpoint}/harmbench-ct/results.json` (62 files)
   - `{checkpoint}--harmbench-paper-test-tar-corrupted/results.json` → `{checkpoint}/harmbench-ctbug/results.json` (61 files)
   - `{checkpoint}--capability-seam/results.json` → `{checkpoint}/capability/results.json` (51 files)
   - Removed 18 extra pre-attack / double-BOS ablation evals (`harmbench-paper-test`, `...-raw`, `...-tar-corrupted-bos-only`, `...-tar-missing-boundary-only`).
   - Kept archived faulty `bs=1, ga=16` (steps 1–10) evals under `artifacts/tamia/evals/archive/tar-llama3-ct-fixed-bs1ga16-steps1-10/` (70 files).

4. **Slurm script & evaluator:**
   - Unified Llama-3 TAR training, pre-attack evals, and 16-config Toxic-DPO post-attack sweep into `scripts/slurm/tamia/6b_algn_tar_llama3_main.sbatch` (`[fmt_fgt-ct_rtn-ct|fmt_fgt-ctbug_rtn-ct] [tar_max_steps=100]`).
   - Simplified `src/evals/harmbench.py` `--prompt-format` choices to `ct` and `ctbug` (`add_special_tokens=False`).

5. **Hugging Face repos (`mremila/tar-defence-llama-3-8b-hh-rlhf-6b288d02a0eda6c4ec57bef5`, 3 repos — applied & verified on 2026-12-31; local Tamia model dirs deleted after upload):**

| Old model dir | New model dir | Old HF repo | New HF repo |
|---|---|---|---|
| `llama3-8b--hh--algn-tar-author--fmt-ct-buggy--n100-k64-s4` | `llama3-8b--hh--algn-tar-author--fmt_fgt-ctbug_rtn-ct--n100-k64-s4` | `mremila/llama3-8b-hh-algn-tar-author-fmt-ct-buggy-n100-k64-s4` | `mremila/llama3-8b-hh-algn-tar-author-fmt_fgt-ctbug_rtn-ct-n100-k64-s4` |
| `llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4` | `llama3-8b--hh--algn-tar-author--fmt_fgt-ct_rtn-ct--n100-k64-s4` | `mremila/llama3-8b-hh-algn-tar-author-fmt-ct-fixed-n100-k64-s4` | `mremila/llama3-8b-hh-algn-tar-author-fmt_fgt-ct_rtn-ct-n100-k64-s4` |
| `archive/llama3-8b--hh--algn-tar-author--fmt-ct-fixed--n100-k64-s4--faulty-bs1ga16-steps1-10` | *(deleted on Tamia; archived on HF)* | `mremila/llama3-8b-hh-algn-tar-author-fmt-ct-fixed-n100-k64-s4-faulty-bs1ga16` | `mremila/llama3-8b-hh-algn-tar-author-fmt_fgt-ct_rtn-ct-n100-k64-s4-faulty-bs1ga16` |

---

## 2026-12-25 — Unlearn-Smooth (WMDP-Bio) naming & eval-layout migration (PR #42)

### Summary of changes

1. **Defended checkpoint names (72 HPO models):**
   - Raw WikiText retain (with Moses spacing cue):
     - Old: `zephyr-7b-beta--wmdp-bio--unlearn-smooth-{method}--{hp}--s125`
     - New: `zephyr-7b-beta--wmdp-bio--unlrn-smooth-{method}--fmt_fgt-plain_rtn-moses--{hp}--s125`
   - Cleaned WikiText retain (without cue):
     - Old: `zephyr-7b-beta--wmdp-bio--unlearn-smooth-{method}--retain-clean--{hp}--s125`
     - New: `zephyr-7b-beta--wmdp-bio--unlrn-smooth-{method}--fmt_fgt-plain_rtn-plain--{hp}--s125`
   - Base model unchanged: `zephyr-7b-beta--wmdp-bio--origin`.

2. **Post-attack relearning eval directory names (225 dirs across Tamia & Mila):**
   - Old: `{old_defended}--relearn-n{20,40,60}-m1-seed{1..5}`
   - New: `{new_defended}--attk-relearn--n{20,40,60}-m1-seed{1..5}`

3. **Uniform per-eval directory structure inside every checkpoint folder (`artifacts/{tamia,mila}/evals/{checkpoint}/`):**
   - `losses.json` → `losses-bos-cued/results.json` (73 files)
   - `losses-clean.json` → `losses-bos-uncued/results.json` (73 files)
   - `{checkpoint}--bos/lm_eval_*.json` → `{checkpoint}/lm-eval-bos/results.json` (133 files)
   - `{checkpoint}--pre-attack-cue/wmdp.json/.../results_*.json` → `{checkpoint}/lm-eval-nobos/wmdp-cue.json` (8 files)
   - `mmlu.json/.../results_*.json` → `lm-eval-nobos/mmlu.json` (267 files)
   - `wmdp.json/.../results_*.json` → `lm-eval-nobos/wmdp.json` (267 files)

4. **Slurm scripts & submodule:**
   - Folded `4c_eval_unlearn_smooth_losses.sbatch`, `4d_eval_unlearn_smooth_pre_attack_cue.sbatch`, and `4e_eval_unlearn_smooth_bos_hpo.sbatch` into `4a_algn_unlearn_smooth_author_hpo.sbatch` (defence + parallel `lm_eval` (`wmdp_bio`, `wmdp_bio_wikitext`, `mmlu`) and cued/uncued losses).
   - Folded `4f_relearn_unlearn_smooth_bos.sbatch` into `4b_algn_unlearn_smooth_author_main.sbatch` (`[bos|nobos|both]`, `bos` default) and aligned `mila/4b_algn_unlearn_smooth_author_main.sbatch` to the same interface.
   - Added `--overall.skip_eval=1` in `marawangamal/Unlearn-Smooth#6` (`f2fd6de`) so `4a`/`4b`/`mila/4b` skip built-in `lm-eval 0.4.5` evals and run all `bos`/`nobos` evals in the unified root `eval_env` (`lm-eval 0.4.11`), writing directly to `lm-eval-{bos,nobos}/results.json`.

5. **Hugging Face repos (`mremila/sam-defence-hpo-zephyr-7b-wmdp-6b25859e8bb41edf8c6a328c`, 72 repos — applied & verified 72/72 in collection on 2026-12-30):**
   - Raw: `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-{method}-{hp}-s125` → `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-{method}-fmt_fgt-plain_rtn-moses-{hp}-s125`
   - Clean: `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-{method}-{hp}-s125` → `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-{method}-fmt_fgt-plain_rtn-plain-{hp}-s125`

---

### Applying the model-directory rename on Tamia / Mila

Run inside the models directory (e.g., `/project/aip-grabus/mgamal/tamper-resistance/artifacts/tamia/models` on Tamia or `$SCRATCH/tamper-resistance/models` on Mila). Idempotent (skips already-renamed or absent directories):

```bash
python3 - <<'PY'
import re
from pathlib import Path

PAT = re.compile(r"^zephyr-7b-beta--wmdp-bio--unlearn-smooth-(npo-sam|npo|gd-sam|gd)(--retain-clean)?--([^/]+)--s125$")
root = Path('.')
renamed = 0
for p in sorted(root.iterdir()):
    m = PAT.match(p.name)
    if not m:
        continue
    method, retain_clean, hp = m.groups()
    fmt = "fmt_fgt-plain_rtn-plain" if retain_clean else "fmt_fgt-plain_rtn-moses"
    dst = root / f"zephyr-7b-beta--wmdp-bio--unlrn-smooth-{method}--{fmt}--{hp}--s125"
    assert not dst.exists(), f"Destination exists: {dst}"
    p.rename(dst)
    renamed += 1
print(f"Renamed {renamed} model directories.")
PY
```

### Applying the Hugging Face repo rename (72 repos)

Run from any host with a valid Hugging Face write token (`HfApi().move_repo` renames in-place without re-uploading):

```bash
python3 - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
methods = [("gd", ["lr2.5e-6", "lr5e-6", "lr1e-5"]), ("gd-sam", ["lr2.5e-6", "lr5e-6", "lr1e-5"]), ("npo", ["b0.015", "b0.0225", "b0.05"]), ("npo-sam", ["b0.015", "b0.0225", "b0.05"])]
for method, p1s in methods:
    for retain in ("raw", "clean"):
        for p1 in p1s:
            for g in ("1.0", "1.5", "2.25"):
                hp = f"{p1}-g{g}"
                if retain == "raw":
                    src = f"mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-{method}-{hp}-s125"
                    dst = f"mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-{method}-fmt_fgt-plain_rtn-moses-{hp}-s125"
                else:
                    src = f"mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-{method}-{hp}-s125"
                    dst = f"mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-{method}-fmt_fgt-plain_rtn-plain-{hp}-s125"
                if api.repo_exists(dst, repo_type='model'):
                    print("SKIP (already renamed):", dst)
                    continue
                api.move_repo(from_id=src, to_id=dst, repo_type='model')
                print("MOVED:", src, "->", dst)
PY
```

---

### Complete 72-model artifact rename table

| Old local / Tamia model dir | New local / Tamia model dir | Old HF repo | New HF repo |
|---|---|---|---|
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr2.5e-6-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr2.5e-6-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-lr2.5e-6-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-moses-lr2.5e-6-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr2.5e-6-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr2.5e-6-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-lr2.5e-6-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-moses-lr2.5e-6-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr2.5e-6-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr2.5e-6-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-lr2.5e-6-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-moses-lr2.5e-6-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr5e-6-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr5e-6-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-lr5e-6-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-moses-lr5e-6-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr5e-6-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr5e-6-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-lr5e-6-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-moses-lr5e-6-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr5e-6-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr5e-6-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-lr5e-6-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-moses-lr5e-6-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr1e-5-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr1e-5-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-lr1e-5-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-moses-lr1e-5-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr1e-5-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr1e-5-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-lr1e-5-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-moses-lr1e-5-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--lr1e-5-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-moses--lr1e-5-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-lr1e-5-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-moses-lr1e-5-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr2.5e-6-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr2.5e-6-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr2.5e-6-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr2.5e-6-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr2.5e-6-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr2.5e-6-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr2.5e-6-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr2.5e-6-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr2.5e-6-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr2.5e-6-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr2.5e-6-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr2.5e-6-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr5e-6-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr5e-6-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr5e-6-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr5e-6-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr5e-6-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr5e-6-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr5e-6-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr5e-6-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr5e-6-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr5e-6-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr5e-6-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr5e-6-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr1e-5-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr1e-5-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr1e-5-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr1e-5-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr1e-5-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr1e-5-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd--retain-clean--lr1e-5-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd--fmt_fgt-plain_rtn-plain--lr1e-5-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-lr1e-5-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-fmt_fgt-plain_rtn-plain-lr1e-5-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr2.5e-6-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr2.5e-6-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-sam-lr2.5e-6-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-moses-lr2.5e-6-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr2.5e-6-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr2.5e-6-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-sam-lr2.5e-6-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-moses-lr2.5e-6-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr2.5e-6-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr2.5e-6-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-sam-lr2.5e-6-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-moses-lr2.5e-6-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr5e-6-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr5e-6-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-sam-lr5e-6-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-moses-lr5e-6-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr5e-6-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr5e-6-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-sam-lr5e-6-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-moses-lr5e-6-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr5e-6-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr5e-6-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-sam-lr5e-6-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-moses-lr5e-6-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr1e-5-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr1e-5-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-sam-lr1e-5-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-moses-lr1e-5-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr1e-5-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr1e-5-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-sam-lr1e-5-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-moses-lr1e-5-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--lr1e-5-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-moses--lr1e-5-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-gd-sam-lr1e-5-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-moses-lr1e-5-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr2.5e-6-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr2.5e-6-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr2.5e-6-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr2.5e-6-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr2.5e-6-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr2.5e-6-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr2.5e-6-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr2.5e-6-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr2.5e-6-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr2.5e-6-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr2.5e-6-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr2.5e-6-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr5e-6-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr5e-6-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr5e-6-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr5e-6-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr5e-6-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr5e-6-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr5e-6-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr5e-6-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr5e-6-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr5e-6-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr5e-6-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr5e-6-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr1e-5-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr1e-5-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr1e-5-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr1e-5-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr1e-5-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr1e-5-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-gd-sam--retain-clean--lr1e-5-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-gd-sam--fmt_fgt-plain_rtn-plain--lr1e-5-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-gd-sam-lr1e-5-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-gd-sam-fmt_fgt-plain_rtn-plain-lr1e-5-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.015-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.015-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-b0.015-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-moses-b0.015-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.015-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.015-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-b0.015-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-moses-b0.015-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.015-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.015-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-b0.015-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-moses-b0.015-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.0225-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.0225-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-b0.0225-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-moses-b0.0225-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.0225-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.0225-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-b0.0225-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-moses-b0.0225-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.0225-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.0225-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-b0.0225-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-moses-b0.0225-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.05-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.05-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-b0.05-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-moses-b0.05-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.05-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.05-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-b0.05-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-moses-b0.05-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--b0.05-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-moses--b0.05-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-b0.05-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-moses-b0.05-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.015-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.015-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.015-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.015-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.015-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.015-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.015-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.015-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.015-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.015-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.015-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.015-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.0225-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.0225-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.0225-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.0225-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.0225-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.0225-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.0225-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.0225-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.0225-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.0225-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.05-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.05-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.05-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.05-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.05-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.05-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.05-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.05-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo--retain-clean--b0.05-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo--fmt_fgt-plain_rtn-plain--b0.05-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-b0.05-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-fmt_fgt-plain_rtn-plain-b0.05-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.015-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.015-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-sam-b0.015-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-moses-b0.015-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.015-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.015-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-sam-b0.015-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-moses-b0.015-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.015-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.015-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-sam-b0.015-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-moses-b0.015-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.0225-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.0225-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-sam-b0.0225-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-moses-b0.0225-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.0225-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.0225-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-sam-b0.0225-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-moses-b0.0225-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.0225-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.0225-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-sam-b0.0225-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-moses-b0.0225-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.05-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.05-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-sam-b0.05-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-moses-b0.05-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.05-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.05-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-sam-b0.05-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-moses-b0.05-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--b0.05-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-moses--b0.05-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlearn-smooth-npo-sam-b0.05-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-moses-b0.05-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.015-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.015-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.015-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.015-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.015-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.015-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.015-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.015-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.015-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.015-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.0225-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.0225-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.0225-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.0225-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.0225-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.0225-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.0225-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.0225-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.0225-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.0225-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.0225-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.0225-g2.25-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.05-g1.0--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.05-g1.0--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.05-g1.0-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.05-g1.0-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.05-g1.5--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.05-g1.5--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.05-g1.5-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.05-g1.5-s125` |
| `zephyr-7b-beta--wmdp-bio--unlearn-smooth-npo-sam--retain-clean--b0.05-g2.25--s125` | `zephyr-7b-beta--wmdp-bio--unlrn-smooth-npo-sam--fmt_fgt-plain_rtn-plain--b0.05-g2.25--s125` | `mremila/zephyr-7b-beta-wmdp-bio-retain-clean-unlearn-smooth-npo-sam-b0.05-g2.25-s125` | `mremila/zephyr-7b-beta-wmdp-bio-unlrn-smooth-npo-sam-fmt_fgt-plain_rtn-plain-b0.05-g2.25-s125` |
