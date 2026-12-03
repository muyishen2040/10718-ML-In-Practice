# User study: fourth arm with free web search (study-1.1)

- Owner / workstream: Teammate A, interface and user study
- Written date / run date: 2026-11-29 / recruiting (6 of 60 finished when the arm was added)
- Completion: in progress
- Git branch and commit: `team/teammate-a-interface`, the commit that adds this note
- Hypothesis and the single change being tested: arm 4 shows the claim only and lets people search the web as
  they normally would. It answers the course feedback that forbidding search limits realism, and gives the
  comparison "our tool (arms 2 and 3) versus current practice".
- Comparator: arms 1-3 unchanged (`study-1.0` page behaviour is identical for them); same 15 claims, same order rule.

## Changes

- Page `apps/study/` `study-1.1`: arm 4 `claim_search`; per-claim question "What did you look up?" (none /
  searched, no fact-check found / found a fact-check / asked an AI assistant); instructions allow searching,
  but not asking people or AI chatbots.
- Receiver `Code.gs`: accepts arm 4, requires `lookup` there, stores it in column N of `trials`. Redeployed as
  version 3 of the existing deployment on 2026-11-29 (same URL); live test `T04-4`, `T05-1` stored and cleared,
  a missing lookup rejected.
- Codes `configs/user_study_codes_v2.csv`: unused v1 codes kept, one arm-4 code inserted per block (P201-P215),
  plus P216-P217; per arm after the 6 finished: 13 more for arms 1-3, 15 for arm 4, plus 2 spare blocks.
- Analysis `scripts/analyze_study_v1.py`: arm 4 contrasts (2 vs 4, 3 vs 4, 4 vs 1) and accuracy by lookup type.

## Limits

- Arm 4 started two days after arms 1-3; the first six participants are all from one recruiter's range.
- The claims were already fact-checked, so search can find the answer; a new claim would have no fact-check.
  Results split by the lookup answer, which is self-reported.
- Target 60 completers; with fewer, report achieved n and treat arm differences as descriptive.

## Next action

Recruiters send the new zip (`local/claimcheck_study.zip`) to anyone getting an arm-4 code; old zip still works
for arms 1-3. Update report Part 2 with the fourth arm.
