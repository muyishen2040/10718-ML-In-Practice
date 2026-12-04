# Colab notebook catalog

Read [the shared handoff](../docs/TEAM_HANDOFF.md) first for Drive shortcuts,
input/output paths and Git publication status. Many expensive runs already have
saved outputs. A notebook's presence does not establish that every cell was run
or that the file is already available on the remote branch.

| Notebook | When to use it | Existing artifact root under `DATA_ROOT/outputs` |
| --- | --- | --- |
| [extension_backend_cpu_colab.ipynb](extension_backend_cpu_colab.ipynb) | Load the saved model/evidence on CPU for a private extension test; see [setup](../apps/COLAB_BACKEND.md) | Runtime-only serving cache; shared inputs unchanged |
| [evidence_reader_followup_colab.ipynb](evidence_reader_followup_colab.ipynb) | Latest completed weighting/distillation/QA study; inspect or reproduce deliberately | `evidence_reader_followup_v2` |
| [evidence_aware_reader_colab.ipynb](evidence_aware_reader_colab.ipynb) | Original NLI scoring and pair-reader reference, before the later weighting correction; reuse cached inputs | `evidence_aware_reader_v1` |

The other 11 workflows are in [the notebook archive](archive/README.md), with
their purpose and reason for archiving. They include original dense/fusion runs,
projection/weak-supervision studies, QA selection, controls and limitation audits.
Read the archive index and saved run configuration before reproducing one.
Their original source snapshots are preserved. Only external dependency-install
paths in older clone-based setup cells were migrated during the root cleanup;
the archive records that change and its original file hashes.

## New team evaluation

The chronological release is ready in
[configs/team_evaluation.json](../configs/team_evaluation.json).
Use [the evaluation guide](../docs/EVALUATION.md) and current CLI runners.
Frozen portable notebooks keep their historical source and split; they do not
automatically consume the new manifest. Do not silently report a historical
grouped holdout as a chronological evaluation.

The final calibration and participant-snapshot analyses use saved predictions
and do not need a GPU or a new notebook. Follow
[FINAL_REPRODUCTION.md](../docs/FINAL_REPRODUCTION.md).

Use a fresh session for a different bundled source/dependency snapshot and write
new outputs to your own Drive folder. Preserve progress bars, resumable journals
and input/configuration binding. The hosted runner now supports bound inputs,
per-attempt budgeting and resume; [scripts/README.md](../scripts/README.md) explains
the offline preflight and deliberate live-call options.
