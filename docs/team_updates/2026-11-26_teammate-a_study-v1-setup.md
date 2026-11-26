# User study v1: three-arm, between-subjects setup

- Owner / workstream: Teammate A, interface and user study
- Written date / run date: 2026-11-26 / not run yet
- Completion: planned (materials ready; receiver must be redeployed before recruiting)
- Git branch and commit: `team/teammate-a-interface`, the commit that adds this note
- Hypothesis and the single change being tested: seeing sources (arm 2), or sources plus the baseline's verdict
  (arm 3), changes the balanced accuracy of accept/withhold trust decisions compared with the claim alone (arm 1).
- Comparator and why it is a fair comparison: different people per arm, assigned by pre-generated codes balanced in
  blocks of three; every arm sees the same 15 claims in a seeded random order. Course feedback asked for each person
  to see one kind of support only, which removes carry-over between conditions that the pilot design allowed.

## Inputs and prediction-time availability

- 15 AVeriTeC official-dev claims (`configs/user_study_claims_v1.json`): the 12 pilot claims plus 00199, 00140 and
  00363. 5 Supported, 10 not; the baseline's accept/withhold decision is wrong on 5 (3 false reassurances, 2 false
  alarms). Deliberate sample; gold labels used only to choose and score.
- Model: the same saved baseline as the pilot (DistilBERT trained on BM25 top three, argmax, no cutoff), replayed
  from saved predictions; `select_study_claims.py build` checked every output against the logged dev prediction.
- Evidence shown in arms 2 and 3: the saved BM25 top-three passages.

## Reproduction and artifacts

- Page: `apps/study/` (`study-1.0`). Codes: `configs/user_study_codes_v1.csv` from `scripts/make_study_codes.py`
  (51 codes, seed 718). Receiver: `apps/study/apps_script/Code.gs` (new columns: arm, condition, share).
- Analysis: `scripts/analyze_study_v1.py`; tests in `tests/test_study_v1.py` and the receiver check.
- Procedure: `docs/USER_STUDY_PILOT.md`, "Main study". Design: `docs/USER_STUDY_DESIGN.md`.

## Results

None yet. Checks done: 17 unit tests pass; each arm was run end to end in a browser against a local stand-in
receiver, and the three submissions passed both the receiver's validation and the analysis script.

## Interpretation and next action

- Target 45 completers (15 per arm); differences of about 15-20 points between two arms are detectable at that size.
- Next: deploy the receiver to a new Sheet, update the local config, test with T codes, then recruit.
- Report: Part 2 of the evaluation document needs the between-subjects design, power and analysis.
