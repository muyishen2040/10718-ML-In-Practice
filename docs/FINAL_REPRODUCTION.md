# Reproduce the final project

Run commands from the repository root. This consolidated code is on
`chore/final-project-cleanup`; record `git rev-parse HEAD` with every run.
It combines the temporal revision, extension/backend and all three teammate
branches. No training, paid API call or new participant collection is required
to recalculate the final cached analyses.

## 1. Setup and shared data

Follow [TEAM_HANDOFF.md](TEAM_HANDOFF.md) to add the shared Drive shortcut and
mount Drive. Use Python 3.11+ and a separate environment for each workflow:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Node.js 18+ is needed for the standalone cached analyses; no npm install:

```bash
node --test tests/final_analysis.test.mjs
node tests/apps_script_receiver_check.js
```

`pytest.ini` limits collection to project tests, excluding downloaded libraries
inside ignored local folders. Neural checks skip when their optional packages
are absent. Hosted-runner tests use mocks, not billable calls.

In Colab, define shared inputs and personal outputs separately:

```python
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
DATA_ROOT = Path('/content/drive/MyDrive/10718_averitec/v2_source_documents')
SHARED_ROOT = DATA_ROOT.parent
OUT = Path('/content/drive/MyDrive/10718_runs/my_name/final_reproduction_v1')
OUT.mkdir(parents=True, exist_ok=True)
```

Existing ranking JSONL files contain retrieved passage text. They are reusable
inputs, not a global search index. See the handoff's artifact table; do not
rerun the 16-million-passage dense search for a verifier or cached analysis.

## 2. Historical and chronological model comparisons

[configs/team_evaluation.json](../configs/team_evaluation.json) binds the released
manifest path/hash and two fold IDs. Follow [EVALUATION.md](EVALUATION.md).
The original [completed revision record](team_updates/2026-11-17_part1-temporal-completed.md)
lists the saved outputs and checks.

To score existing official-dev predictions with gold labels joined by claim ID:

```bash
python scripts/score_trust_predictions.py --data-root DATA_ROOT --split dev --predictions PREDICTIONS_JSONL --output outputs/dev_trust_metrics.json
```

Replace uppercase placeholders with actual paths. The scorer checks complete
claim coverage, duplicates and gold labels. Leave `--threshold` absent to use the
saved class decision; supply a validation-selected threshold only for that policy.

For a released temporal partition:

```bash
python scripts/score_trust_predictions.py --data-root DATA_ROOT --manifest SPLIT_MANIFEST_JSON --fold spring_2020 --partition evaluation --predictions PREDICTIONS_JSONL --threshold 0.25 --output outputs/spring_trust_metrics.json
```

The 0.25 example is Spring logistic regression's recorded cutoff, not a universal
threshold. Each model/window must use its own frozen selection.

To repeat a fit/validation/evaluation run in a Colab code cell:

```python
import runpy, sys
sys.argv = [
    'run_part1_revision.py', 'train',
    '--data-root', str(DATA_ROOT), '--shared-root', str(SHARED_ROOT),
    '--output', str(OUT), '--fold', 'spring_2020', '--family', 'logistic',
]
runpy.run_path('scripts/run_part1_revision.py', run_name='__main__')
```

Use `summer_2020` for Summer. DistilBERT requires the neural environment and a GPU;
change `--family` to `distilbert`. Keep the same output directory to reuse
validated completed trials. The runner stores selection before evaluation and
does not refit on validation. The NLI reader's separate temporal route is in
[its run record](team_updates/2026-11-18_teammate-b_reader-temporal-folds.md).

## 3. Calibration and abstention from cached probabilities

Download the four JSONL files into ignored `local/final_inputs/`.
The links identify the exact pre-refit reader checkpoints used in the analysis:

| Local filename | Source |
| --- | --- |
| `qa_holdout.jsonl` | [Question-focused holdout](https://drive.google.com/file/d/1iwnB2GeG_u3Z37IvW6XAm-lwm8ZJL80W/view) |
| `qa_dev.jsonl` | [Question-focused dev](https://drive.google.com/file/d/1OmSTLYpej7ah210g3zNlN3YuS9ULzYON/view) |
| `raw_holdout.jsonl` | [Raw-reader holdout](https://drive.google.com/file/d/1M0z5uXdymhn8p-tccEUdjYNreDkeJOtf/view) |
| `raw_dev.jsonl` | [Raw-reader dev](https://drive.google.com/file/d/1hqOXfCeiME4hqvAG8AUJ57we-xyQuGm8/view) |

```bash
node scripts/run_cached_uncertainty_study.mjs local/final_inputs/qa_holdout.jsonl local/final_inputs/qa_dev.jsonl local/final_inputs/raw_holdout.jsonl local/final_inputs/raw_dev.jsonl outputs/uncertainty_results.json
```

Create `outputs/` first if absent. Each row needs `claim_id`, `true_label`,
`predicted_label` and a normalized four-label `probabilities` map.
The runner validates populations, labels, probabilities and holdout/dev separation.
[configs/uncertainty_study.json](../configs/uncertainty_study.json) records checkpoint
and weight hashes plus holdout IDs. It does not download or rerun model weights.

This is the dependency-free implementation originally saved in the analysis
workbook's `Code` tab, with input validation and an importable entry point added.
The 303-claim holdout is deterministically split into calibration (152) and cutoff
selection (151) by class-stratified FNV-1a ordering of `718:claim_id`.
Calibration and operational cutoffs use only these held-out training claims.
The report's exact-80%-coverage comparison ranks unlabeled dev scores and is
explicitly marked a diagnostic, separate from fixed validation cutoffs.

The output includes calibration tables, reliability bins, fixed cutoffs,
matched-coverage diagnostics, class-specific coverage, retained claim IDs,
and paired Brier intervals. Do not substitute refitted-model predictions or
temporal-fold predictions without making a new analysis version.

## 4. Participant study snapshot

The study is a standalone page using precomputed evidence and DistilBERT verdicts.
It does not need the extension backend. Setup:
[USER_STUDY_DESIGN.md](USER_STUDY_DESIGN.md).

1. Export the response spreadsheet's **raw** tab as CSV. The first four columns
   must be `server_time, participant_id, finished_at, json`.
2. Download [the displayed DistilBERT prediction file](https://drive.google.com/file/d/1iOtlwBRl3mKomYYPgbG7wjnrVvl6SdU7/view).
3. Put both files in ignored `local/final_inputs/` and run:

```bash
node scripts/analyze_field_snapshot.mjs local/final_inputs/study_raw.csv local/final_inputs/frozen_distil_dev.jsonl outputs/field_results.json
```

The snapshot cutoff is fixed at `2026-12-01T13:20:30.671Z`, excluding later
submissions from the final report. It checks the claim set, labels, arm,
displayed predictions, confidence and timing, then keeps the earliest received
submission per participant code. Expected counts are 34 raw submissions,
32 retained codes and 480 judgments. Missing or edited source data should be
investigated rather than forcing these counts.

The output includes participant-level data and must remain private/ignored.
Public aggregate results are in [FINAL_RESULTS.md](FINAL_RESULTS.md).
Participant-level Welch intervals condition on the selected claims and cannot
verify eligibility or random allocation. Older field snapshots remain in the
workbook as dated records. The earlier 12-claim within-person pilot uses
`scripts/analyze_study_results.py`; the general 15-claim study runner is
`scripts/analyze_study_v1.py`. Neither is the frozen final-snapshot entry point.

## 5. Demo and hosted API tooling

- **Extension + CPU backend:** [apps/COLAB_BACKEND.md](../apps/COLAB_BACKEND.md).
  Uses saved models/rankings for benchmark claims, a private Colab runtime and
  a local relay. The study page is a separate interface.
- **Local fixture demo:** [apps/SETUP.md](../apps/SETUP.md). No trained weights
  are needed for fixture responses.
- **Hosted API pilot:** install `requirements/hosted.txt` and run
  `python scripts/run_hosted_pilot.py` for an offline preflight.
  `--live` or `--check-key` uses the provider; only run deliberately with a
  separate output directory and credentials outside Git.
  [The recorded synthetic test](team_updates/2026-11-16_teammate-c_synthetic-smoke.md)
  is not an official-dev accuracy result.

## Reference sources

[Analysis workbook](https://docs.google.com/spreadsheets/d/1hCjnOj_--zdABhYLo6TiGXOJR__1PmdS5TDqzPU1tuE/edit)
contains the original analysis code and detailed tables. Latest field results
are in `Field_Dec03_*`; the older `FieldSummary` tabs are earlier snapshots.
[TEAM_HANDOFF.md](TEAM_HANDOFF.md) links all earlier assignment reports.
Use [FINAL_RESULTS.md](FINAL_RESULTS.md) for the current aggregate summary.
