# Final project results

Updated December 3, 2026. This summary distinguishes historical development-set
comparisons, chronological evaluations and participant judgments.
[Reproduction instructions](FINAL_REPRODUCTION.md) give the input files and commands.
The original experiment history remains in [TEAM_PROGRESS.md](TEAM_PROGRESS.md).

## Metrics and populations

Map Supported to **accept**, and Refuted, Not Enough Evidence and Conflicting
Evidence to **withhold trust**. Withholding trust does not assert that a claim is false.

Balanced accuracy (BA) is the mean of the correct acceptance rate among Supported
claims and correct withholding rate among other claims:

`BA = 1 - 0.5 × (FR / number of other claims + FA / number of Supported claims)`.

False reassurance (FR) counts other claims accepted. False alarm (FA) counts
Supported claims withheld. Rates always use those respective denominators.
The assistant displays at most three evidence passages.

## Historical official development set

All verdict rows below use the same 500 claims: 122 Supported and 378 other.
The labels come from AVeriTeC. BA was recalculated from saved predictions;
these historical models were originally selected under a four-class objective.
Official dev was inspected repeatedly and these comparisons are exploratory.
Official test remains untouched.

| Verifier | Input | BA | FR / 378 | FA / 122 |
| --- | --- | ---: | ---: | ---: |
| Qwen3-4B | BM25 top three | 0.7356 | 110 | 29 |
| Qwen3-4B | Claim only | 0.5601 | 32 | 97 |
| Qwen3-4B | Annotated answers | 0.7976 | 26 | 41 |
| TF-IDF + logistic regression | BM25 top three | 0.5996 | 61 | 78 |
| TF-IDF + logistic regression | Claim only | 0.5967 | 57 | 80 |
| TF-IDF + logistic regression | Annotated answers | 0.6511 | 50 | 69 |
| DistilBERT | BM25 top three | 0.5824 | 74 | 78 |
| Same BM25-trained DistilBERT | BGE-small top three | 0.6015 | 72 | 74 |
| Same BM25-trained DistilBERT | BM25+BGE fusion top three | 0.6111 | 74 | 71 |
| DistilBERT | Claim only | 0.6314 | 68 | 68 |
| DistilBERT | Annotated answers | 0.7430 | 58 | 44 |

The BGE and fusion rows change only the passages at inference; the verifier's
weights stay fixed. Annotated-answer rows are diagnostic controls because
fact-checkers' answers are unavailable for a new claim.

Retrieval is evaluated separately on 386 claims with matched source-URL judgments.
The other 114 dev claims are unjudged. A matching URL does not establish that
the passage itself resolves the claim.

| Retriever | URL-proxy Hit@3 | Claims hit / 386 |
| --- | ---: | ---: |
| BM25 | 0.1969 | 76 |
| BGE-small | 0.1813 | 70 |
| Reciprocal-rank fusion | 0.1839 | 71 |

Dense retrieval did not improve URL coverage here. Fusion still helped the frozen
verifier, illustrating that this source proxy does not fully capture evidence usefulness.

## Chronological evaluation

These windows are inside official train, separate from the 500-claim dev table.
Each has earlier fit data, a following validation period for model/cutoff selection,
and later evaluation claims. There is no refit after selection.

- **Spring:** 1,411 fit, 355 validation, 575 evaluation claims (97 Supported, 478 other).
- **Summer:** 1,870 fit, 468 validation, 611 evaluation claims (172 Supported, 439 other).

Argmax chooses the largest of four class scores. The binary cutoff accepts when
`P(Supported) >= τ`. Settings and cutoffs were chosen on validation before
evaluating the later period.

| Window | Model | Selected setting | BA: argmax → cutoff | FR: argmax → cutoff | FA: argmax → cutoff |
| --- | --- | --- | ---: | ---: | ---: |
| Spring | Logistic regression | C=10; τ=0.25 | 0.5841 → 0.6229 | 28 → 124 | 75 → 48 |
| Spring | DistilBERT | LR=2e-5; 2 epochs; τ=0.20 | 0.5827 → 0.6874 | 54 → 151 | 70 → 30 |
| Summer | Logistic regression | C=1; τ=0.20 | 0.6212 → 0.6245 | 62 → 271 | 106 → 23 |
| Summer | DistilBERT | LR=2e-5; 3 epochs; τ=0.15 | 0.6465 → 0.6628 | 73 → 194 | 93 → 40 |

Cutoffs improved BA by reducing false alarms, with increased false reassurance.
These two error types explain the tradeoff rather than establishing a uniform
safety gain. [Completed run record](team_updates/2026-11-17_part1-temporal-completed.md)
documents settings, exclusions and verification.

The merged local-method work also records a later NLI-reader temporal comparison.
Its artifacts and unequal search budgets are documented in the
[teammate's run record](team_updates/2026-11-18_teammate-b_reader-temporal-folds.md).
Those runs were not re-scored during repository cleanup and do not retroactively
change the report's original model-selection record.

## Uncertainty: calibration and abstention

This analysis uses cached probabilities from two additional
`cross-encoder/nli-deberta-v3-small` readers, rather than the DistilBERT above:

- **Question-focused:** `qa_same3_d0`, using generated questions, extracted answer
  spans and source context.
- **Raw-passage:** `raw_sample_d01`, using passage text with corrected class weighting.

Both are the pre-refit `checkpoint-519` models. Their common 303-claim training
holdout was divided into 152 calibration and 151 cutoff-selection claims.
Temperature scaling and monotone Platt scaling were fitted on calibration only.
The original four-way decisions and trained weights stayed frozen.
Official dev provides 500 later evaluation claims.

| Reader | Raw binary Brier score | Temperature | Platt |
| --- | ---: | ---: | ---: |
| Question-focused | 0.16639 | 0.16646 | 0.16630 |
| Raw-passage | 0.15916 | 0.15876 | 0.15595 |

Lower Brier is better. Calibration changes were small; the raw-reader Platt
improvement's paired 95% interval includes zero.

At exactly 80% dev coverage (400 retained claims), the following is a
score-ranking diagnostic, not an operational threshold chosen on dev labels:

| Reader | Confidence for retaining verdicts | Errors / 400 | BA on retained claims | Supported coverage |
| --- | --- | ---: | ---: | ---: |
| Question-focused | Maximum four-way score | 92 | 0.6837 | 89 / 122 |
| Question-focused | Binary decision confidence | 78 | 0.5508 | 81 / 122 |
| Raw-passage | Maximum four-way score | 83 | 0.6924 | 93 / 122 |
| Raw-passage | Binary decision confidence | 68 | 0.5058 | 68 / 122 |
| Raw-passage | Platt binary confidence | 67 | 0.6325 | 81 / 122 |

Binary confidence is `P(Supported)` for an accept decision and
`1-P(Supported)` for a withholding decision. Fewer retained errors can coincide
with worse BA because abstention changes which claim groups receive verdicts.
Temperature scaling preserves the binary ranking, so it cannot change retention
at matched coverage. Fixed cutoffs selected on the held-out cutoff partition are
reported separately by the analysis script. These findings concern model behavior;
the participant study did not display an abstention policy.

## Participant study

The frozen response snapshot ends at **2026-12-01 13:20:30.671 UTC**.
It has 34 submissions. Keeping the earliest received submission per participant
code removes two later repeats, leaving **32 codes and 480 judgments**.
Each session uses the same 15 claims: five Supported and ten other.
A code is treated as one participant; identity, eligibility and randomized
allocation cannot be verified from the export alone.

| Condition | Codes | Judgments | Mean participant BA | FR | FA | Median claim time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claim only | 10 | 150 | 0.5500 | 38 / 100 | 26 / 50 | 10.45 |
| Claim + evidence | 9 | 135 | 0.7611 | 35 / 90 | 4 / 45 | 25.60 |
| Claim + evidence + verdict | 10 | 150 | 0.7900 | 26 / 100 | 8 / 50 | 24.21 |
| Claim + ordinary web search | 3 | 45 | 0.9167 | 5 / 30 | 0 / 15 | 40.89 |

BA is computed per participant and averaged equally within condition. Time is the
median of participant median claim times. Only the fourth condition permits
search; it was added later and has a very small sample.

Evidence plus verdict exceeds claim-only by **24.0 percentage points**, with an
unadjusted participant-level Welch 95% interval of **14.7 to 33.3 points**.
The evidence-plus-verdict minus evidence-only difference is **2.9 points**
(interval **−3.7 to 9.5**), so the additional verdict benefit is uncertain.
Intervals condition on these selected claims; they do not establish randomized
allocation or generalization to a new claim population.

The study displays the saved BM25 + DistilBERT verdicts. The extension backend,
the study page and the uncertainty readers are separate evaluated components.
The API-model branch establishes a bounded synthetic smoke test, not a completed
500-claim hosted-model evaluation.

## Source record

- [Final analysis workbook](https://docs.google.com/spreadsheets/d/1hCjnOj_--zdABhYLo6TiGXOJR__1PmdS5TDqzPU1tuE/edit):
  uncertainty tables and code; latest field tables are `Field_Dec03_*`.
- [Current final report draft](https://docs.google.com/document/d/1u0Cw85em75iPX330k_nFemA5BJpH9MyZ0FxHrgZ7dbM/edit).
- [Study response sheet](https://docs.google.com/spreadsheets/d/1p-8g7bO6rnt6iv9ZPPCIAA6fpKJUQTb1-hh_b0aZvBM/edit):
  restricted participant-level source; do not copy its responses into Git.
- [Earlier experiment history](TEAM_PROGRESS.md) and [individual teammate updates](team_updates/).
