# User study pilot: assistant vs claim-only, 5 participants

- Owner / workstream: Teammate A, interface and user study
- Written date / run date: 2026-11-19 / 2026-11-17 to 2026-11-19
- Completion: completed (5 participants analysed). Not a powered study.
- Git branch and commit: `team/teammate-a-interface`. Page, claim selection and receiver in the commits up to
  "Keep the study receiver URL and token in a git-ignored config file"; later analysis changes are in the commit that
  adds this note. The participant page ran from a zip, with a local-only config file holding the receiver URL and token.
- Hypothesis and the single change being tested: seeing the assistant (verdict plus three source passages) changes the
  balanced accuracy of accept/withhold trust decisions compared with judging a claim alone. No search allowed in either.
  Descriptive pilot; no hypothesis was confirmed.
- Comparator and why it is a fair comparison: the same person judging other claims without the tool; claims rotate
  across tool/no-tool by group (counterbalanced), so each claim appears in both conditions across participants.
  Fairness is limited: five people, hand-picked claims, one or two Supported claims per person per condition.

## Inputs and prediction-time availability

- Dataset version and split: AVeriTeC official dev, 12 of the 500 claims (2020). Chosen with
  `scripts/select_study_claims.py` (seed 718) and curated by hand; IDs and sets in `configs/user_study_claims.json`.
  Not a random sample: about half are claims the baseline classified wrongly.
- Shared evaluation protocol: `configs/team_evaluation.json` status was `pending`; this study does not use a fold.
- Evidence available at prediction time: the saved BM25 top-3 passages for each claim
  (`bm25/dev_bm25_top20_v2/dev_rankings.jsonl`). The assistant is the saved baseline, DistilBERT trained on BM25 top-3
  (`initial_ml_solution_rerun_bs16/transformer/bm25_top3/final_model`), argmax label, no cutoff. Outputs are replayed
  from saved predictions; the build step checks each against the logged dev prediction.
- Privileged annotations: gold labels are used only to choose claims and score answers. They are not in the participant
  files, and the model never reads them.

## Reproduction and artifacts

- Page: `apps/study/` (static; counterbalancing groups 1-4 via study code, e.g. `P01-1`). Procedure and receiver setup:
  `docs/USER_STUDY_PILOT.md`; design: `docs/USER_STUDY_DESIGN.md`.
- Data collection: Google Apps Script web app writing to a Google Sheet (`trials`, `participants`, `raw` tabs). No names,
  emails, IP addresses or browser strings were collected. Study codes are not linked to names in shared files.
- Analysis: `python3 scripts/analyze_study_results.py --raw-csv raw_sheet.csv --gold claims_12.csv ...`. The script validates
  each participant, then computes the report Part 1 metrics.
- Data and handoff package (not in git, generated data): `local/study_package/` on the owner's machine, to be shared
  through the team Drive. It holds the raw sheet export, per-judgement and per-participant tables, a README and the summary.
- Mode: benchmark replay of saved model outputs. Not a live check and not new inference.

## Results

Five participants: P01 (group 1), P02 (2), P03 (3), P04 (4), P05 (1). Descriptive only.

| | Control (claim only) | Assistant |
| --- | --- | --- |
| Balanced accuracy (mean over participants) | 51% | 75% |
| Decision accuracy | 57% | 63% |
| Four-way accuracy | 23% | 53% |
| False reassurance (non-Supported accepted) | 9/23 | 11/22 |
| False alarm (Supported not accepted) | 4/7 | 0/8 |
| Mean confidence (1-5) | 2.9 | 4.0 |
| Median time per claim | 10 s | 41 s |

Assistant minus control, balanced accuracy: +24 percentage points, SD 29, 95% t interval -12 to +60 (n=5).
The assistant's accept/withhold decision was wrong on 10 assisted judgements; participants repeated that decision on 2.
Participants opened at least one source on 26 of 30 assisted judgements. Receiver check: 5 participants, 60 trial rows,
5 raw rows, all agreeing. Cleaned before analysis: one practice run and one entry typed with the wrong study code
(P02 for P03). P03 is a different person.

## Interpretation and next action

- What the results establish: the page, receiver, counterbalancing and scoring work end to end; participants read the
  sources and did not simply copy the verdict.
- What remains a hypothesis or unverified: any benefit. The balanced-accuracy gain came from fewer false alarms while
  false reassurance rose, and the interval is wide.
- Failure cases or subsets where the comparator is better: false reassurance was higher with the assistant (50% vs 39%).
- Whether the result justifies expanding the experiment: only after rebalancing the claim sets to at least two
  Supported claims each (now 2 and 1), adding a willingness-to-share item (not collected), and fixing the study model.
- Dependency or concrete request for another workstream: confirm the model and decision rule that count as frozen for
  the field-evaluation description (B), and power/analysis choices for Part 2 (analysis owner).
