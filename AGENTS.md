# Known bugs

In Axolotl YAML files, `message_property_mappings` properties must be strings.

# Storage

Do not create environments or caches under home. Use `$SCRATCH` for persistent
storage and `$SLURM_TMPDIR` for per-job environments.

# Worktrees

Keep additional code worktrees under `<repo>/.worktrees/`. Name each worktree
after its branch with `/` replaced by `-` (for example, branch `feat/add-thing` uses
`.worktrees/feat-add-thing`) and use the same worktree name on every host. Keep
large generated artifacts in `$SCRATCH` and link them into the worktree when
needed; do not use scratch as the code-worktree location.

Before running jobs or reporting results from another host, verify the worktree
path, branch, commit, and status there. A local commit does not update another
host's checkout.

# Repository hygiene

Prefer extending or parameterizing an existing maintained entry point over
adding a near-duplicate script. Put reusable workflow scripts in the appropriate
directory under `scripts/` and retained one-off or exploratory utilities in
`scripts/misc/`. Delete purely temporary scripts after use instead of leaving
them in the repository or worktree root.
