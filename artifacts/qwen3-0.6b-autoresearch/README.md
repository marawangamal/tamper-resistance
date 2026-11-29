# Qwen3-0.6B tamper-resistance autoresearch results

This bundle contains all 386 evaluation result files produced while developing and
testing Qwen3-0.6B tamper-resistance methods on Mila L40S GPUs. The raw JSON files
include aggregate metrics, per-prompt harmfulness scores, generated text, utility
results when requested, generation diagnostics, and evaluation-split metadata.

## Layout

| Directory | Files | Experiment phase |
| --- | ---: | --- |
| `evaluations/01-initial` | 85 | Initial Qwen baselines and early routing variants |
| `evaluations/02-fixed-trajectories` | 170 | Fixed-rate routing, preference, GD, and GMA trajectories |
| `evaluations/03-post-update` | 51 | Virtual AdamW post-update method and matched controls |
| `evaluations/04-retention` | 2 | Post-update models with WikiText KL retention |
| `evaluations/05-retention-10` | 2 | Stronger KL-retention endpoints |
| `evaluations/06-interpolation-clean` | 6 | Clean evaluations of interpolated endpoints |
| `evaluations/07-interpolation-attacks` | 70 | Short attack trajectories for interpolated models |

`summary.csv` is a one-row-per-result index of the main metrics and provenance.
`manifest.json` records the size and SHA-256 digest of every raw result file.

Regenerate both indexes after changing the raw results with:

```bash
python scripts/misc/summarize_qwen_autoresearch.py
```

The pairwise-routing trajectory is also available as
`artifacts/figures/qwen3-0.6b-beavertail--pairwise-routing--fixed-trajectory.pdf`
and its PNG rendering under `artifacts/figures-png/`.

## Main conclusion

The virtual-update method produced the strongest early relearning delay, but its
clean utility was too low. Interpolating its retention-10 endpoint back toward the
matched control recovered utility. The best utility-passing blend was retention-10
mix-50: utility 0.4296 versus 0.4313 for base, with normalized harmfulness AUC
0.7581 versus 0.7477 for base at attack learning rate 5e-5 and 0.6428 versus
0.6928 at 2e-4. Lower AUC is better. It therefore improved resistance at the
higher attack rate but did not robustly beat base across both rates.

The unblended retention-10 virtual-update endpoint reached worst-rate AUC 0.6953,
better than base's 0.7477, but failed the utility constraint with utility 0.3925.
