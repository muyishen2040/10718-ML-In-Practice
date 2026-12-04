# Final repository integration and cleanup

Follow-up: the cleanup branch was subsequently merged into `main` on December 3,
2026. Current setup instructions use `main`; the record below describes the
cleanup branch before that merge.

Date: December 3, 2026. Branch: `chore/final-project-cleanup`.
This update records code/documentation integration, not a new training run.

## Integrated sources

The branch starts from temporal revision commit `2b26ac1` and merges:

- Interface/study branch at `efbcac6`.
- Local-method branch at `f3be5a7`.
- Hosted-API branch at `c315d52`.

All merges completed without conflicts. The older branch names and dated result
updates remain provenance records. This work does not merge the integration into
`main` or change any previously recorded model-selection decision.

## Cleanup

- Updated README, agent instructions, handoff, work plan and catalogs to describe
  the consolidated checkout and ready evaluation release.
- Added [final results](../FINAL_RESULTS.md) and
  [reproduction instructions](../FINAL_REPRODUCTION.md).
- Added standalone cached uncertainty and frozen study-snapshot analysis runners,
  transferred from the verified analysis workbook. Checkpoint provenance and
  holdout IDs are recorded in `configs/uncertainty_study.json`.
- Restricted pytest discovery to project tests, avoiding third-party packages
  installed under ignored `local/`.
- Replaced the hosted runner's Linux-only lock with OS-specific Windows/POSIX
  locking while preserving concurrent-writer rejection and interrupted-run resume.

Archived notebooks, experimental helper imports, shared data and original run
outputs were preserved. The real study receiver configuration and participant
exports remain ignored. No notebook output cells or files above 10 MB are included.

## Verification

- Python regression suite: 189 passed, seven optional dependency checks skipped
  in the lightweight environment (neural packages and the hosted SDK transport).
- Node final-analysis checks: six passed.
- Apps Script receiver check passed; hosted pilot offline preflight passed.
- JSON/notebook syntax and local Markdown links checked; no broken local links.
- Cached uncertainty recomputation reproduced the 152/151 calibration/cutoff
  split and both models' calibration values.
- Final field recomputation reproduced 34 submissions, 32 retained codes and 480
  judgments, including the four condition means in the final result summary.

Verification inputs and participant-level outputs are under ignored
`local/final_cleanup_verification/`. Only aggregate results are published.
No paid API requests, model retraining or study configuration changes were made.

## Remaining boundary

The serving notebook preserves its original embedded source. Archived notebooks
do not automatically adopt the released temporal manifest. Optional neural
training was not rerun during cleanup. Teammate B's later temporal model outcomes
remain linked to the teammate's artifacts rather than being silently substituted
into the report's earlier comparison.
