# User study design

Owner: Teammate A (interface). Main study (`study-1.0`) started 2026-11-27; a fourth arm with free web
search was added on 2026-11-29 (`study-1.1`) after six participants had finished. The earlier
within-subject pilot (5 people, `pilot-0.1`) is described at the end. Nothing here claims a benefit;
results depend on the data.

## Main study: four arms, between subjects

Changed after course feedback: a person sees one kind of support for every claim, so nothing learned in
one condition carries into another.

- Question: does seeing sources, or sources plus the baseline's verdict, change how accurately people
  decide to accept (gold Supported) or withhold trust from (Refuted, Not Enough Evidence, Conflicting
  Evidence) unfamiliar claims? And how does that compare with what people do today, searching on their own?
  No searching in arms 1-3; arm 4 may search freely.
- Arms (1 : 1 : 1 : 1):

| Arm | Condition | What the participant sees |
| --- | --- | --- |
| 1 | `claim_only` | The claim only |
| 2 | `evidence` | The claim and the three BM25 passages, labelled as found by a search system |
| 3 | `evidence_verdict` | The claim, the saved baseline's verdict (DistilBERT trained on BM25 top three, argmax, no cutoff) with its caution line, and the same three passages |
| 4 | `claim_search` | The claim only; may search the web in another tab (no asking people or AI chatbots). After each claim: what they looked up (nothing / searched, no fact-check found / found a fact-check / asked an AI assistant) |

- Why arm 4: course feedback said that forbidding search limits realism. Arm 4 is the realistic comparison,
  current practice without our tool. Arms 1-3 stay without search so that any difference among them comes
  from what the page shows. Caveat: these claims were already fact-checked, so searching can find the answer
  directly; for a new claim no fact-check exists yet. The lookup answer lets the analysis separate the two.
- Arm 4 started after six participants (two in each of arms 1-3). From then on codes come in blocks of four
  (`configs/user_study_codes_v2.csv`), so arm 4 is recruited alongside the others, not at the end.

- Every participant judges all 15 claims in a seeded random order, after one made-up practice claim shown
  in their own arm's format. Per claim: one of the four labels, confidence 1-5, and "Would you share this
  claim?" (yes / not sure / no). Time and opened sources are logged. Survey items differ by arm.
- Assignment: study codes `P###-<arm>` from `configs/user_study_codes_v1.csv` (made by
  `scripts/make_study_codes.py`, seed 718): 51 codes, arms balanced in blocks of three, so any three
  consecutive codes cover all arms. `configs/user_study_codes_v2.csv` (`--add-search-arm`, seed 7184) keeps
  every unused v1 code and inserts one arm-4 code `P2##-4` into each unused block, plus two extra arm-4 codes
  (P216, P217) to bring arm 4 level; hand-out order is the `order` column. Hand codes out in order, never reuse one; give each recruiter a run of
  consecutive codes. A link `index.html?a=<arm>&p=<id>` also works. The page refuses to start without a valid code.
- Target 60 completers (15 per arm). Roughly, with a participant-level SD of 0.15 to 0.20 in balanced
  accuracy, 15 per arm detects a difference of about 15 to 20 percentage points between two arms
  (two-sided 5%, 80% power); smaller differences, likely between arms 2 and 3, may not be distinguishable.
- Primary outcome: each participant's balanced accuracy over the 15 claims, averaged within arm; arm 3 vs 1
  is the primary contrast; 2 vs 4 and 3 vs 4 (the tool against searching on one's own), 2 vs 1 and 3 vs 2 are
  secondary (Welch intervals). In arm 4, accuracy is also reported by what was looked up. Secondary: false reassurance and
  false alarm with their denominators, four-way accuracy, confidence, time, share rates (including sharing
  non-Supported claims), and over-reliance: on the 5 claims where the baseline's accept/withhold decision is
  wrong, how often people make that same decision in arm 3 compared with arms 1 and 2.

### The 15 claims

The 12 pilot claims plus three (`configs/user_study_claims_v1.json`). 5 Supported, 10 not. The baseline's
accept/withhold decision is right on 10 and wrong on 5, close to its 68% decision accuracy on eligible dev
claims. Deliberately chosen, not a random sample; gold labels are only used to choose and to score.

| Claim | Gold | Baseline | Baseline decision | Claim |
| --- | --- | --- | --- | --- |
| 00047 | Conflicting | Conflicting | right | Joe Biden said he wants to ban fracking in the US. |
| 00058 | Conflicting | Refuted | right | Russia sent medical aid to the US, in the form of medical equipment to h… |
| 00093 | Supported | Refuted | false alarm | US Judge Amy Coney Barrett graduated at the top of her law school class … |
| 00112 | Refuted | Supported | false reassurance | The Median White Household Wealth In The US Is 81 Times that of The Blac… |
| 00135 | Not enough evidence | Supported | false reassurance | No one lost their health care because of the Wellmark and Iowa Farm Bure… |
| 00140 | Supported | Refuted | false alarm | Charlotta Bass was the first Black woman to run for vice president in 19… |
| 00141 | Refuted | Refuted | right | China seek for court’s approval to kill the over 20,000 coronavirus pati… |
| 00199 | Supported | Supported | right | For a cumulative 29 of Nigeria's 60 years of existence as a nation, Nige… |
| 00246 | Refuted | Conflicting | right | A “new virus” disease called Novel Bunya V!rus that is caused by ticks i… |
| 00257 | Supported | Supported | right | A Maryland man was sentenced to a year in jail for throwing parties. |
| 00357 | Supported | Supported | right | Edo State in Nigeria has a 19% unemployment rate. |
| 00363 | Refuted | Refuted | right | Antifa Admit to Igniting Fires All Over The Country To Draw Attention To… |
| 00375 | Not enough evidence | Not enough evidence | right | Nigeria was the third most terrorised in the world in 2020, after Afghan… |
| 00467 | Refuted | Refuted | right | Suresh Raina, the Chennai Super Kings (CSK) cricketer, has withdrawn fro… |
| 00499 | Refuted | Supported | false reassurance | The first night of the US Republican National Convention had 128.4 milli… |

### Running it and analysis

Setup and procedure: [USER_STUDY_PILOT.md](USER_STUDY_PILOT.md) ("Main study"). The receiver
(`apps/study/apps_script/Code.gs`) expects `arm`, `condition` and a share answer per claim, and a `lookup`
answer per claim in arm 4 (last column of `trials`). Analysis:

```bash
python3 scripts/analyze_study_v1.py --raw-csv raw.csv --gold <claims CSV or dev predictions> \
  --csv judgements.csv --participants-csv participants.csv --summary-md summary.md
```

It validates each submission (15 claims, arm matches what was shown, answers present, lookup answers only in
arm 4, no reused codes) and
skips pilot submissions.

# Pilot (within-subject, superseded)

The pilot page is in git history (commit `e2e8bab`); `apps/study/` now runs the main study. The pilot
analysis uses `scripts/analyze_study_results.py`.


Owner: Teammate A (interface). Status: draft for the team, pilot not yet run. Written 2026-11-14.
Course feedback this responds to: the real test of the system is whether users decide not to
trust claims that are refuted; retrieval and classifier metrics are only proxies. Nothing here
claims a benefit yet; a working page is not evidence that the interface helps.

## Question

Does seeing the screening tool (a preliminary verdict plus three source passages) change whether
people correctly decide to **accept** a claim (gold label Supported) or **withhold trust** (gold label
Refuted, Not Enough Evidence or Conflicting Evidence)?

Secondary: confidence, time per claim, how often a wrong verdict is followed (over-reliance),
whether participants open the sources, and short survey ratings.

## Design

- Within-subject, two conditions. **Unassisted**: the claim only. **Assisted**: the claim plus the
  tool panel (same layout as the browser extension popup, including its caution that the baseline agreed
  with reference labels about half the time). Both conditions forbid searching the web. Reason: the
  benchmark claims come from fact-checking sites, so a web search would usually reveal the answer for
  both conditions. The study therefore simulates a person who cannot or will not look elsewhere.
- Each participant sees 12 claims: 6 unassisted, 6 assisted, in two blocks of six, after one made-up
  practice claim. Order within a block is shuffled with a seed from the participant ID.
- Counterbalancing: claims are split into sets A and B (6 each). Four groups:

| Group | Tool block first? | Claim set shown with the tool | Set shown without it |
| --- | --- | --- | --- |
| 1 | yes | A | B |
| 2 | no | A | B |
| 3 | yes | B | A |
| 4 | no | B | A |

  Every claim is seen with and without the tool across participants, and block order is balanced.
  Give each participant a link with `?g=<1-4>&p=<id>` (target 6 people per group, 24 total; 20-30 is the
  range in the proposal). Without `g` the page picks a group at random, which does not stay balanced.
- Answer per claim: one of the four labels, plus confidence 1-5. Time is recorded from display to
  answer. Which sources were opened is logged. After the tasks: three 5-point items about the tool,
  one optional comment. One background item (how often people check claims).
- Single model for the whole study: the saved baseline (DistilBERT trained on BM25 top-3; 0.52
  accuracy and 0.347 macro-F1 on the 500 official dev claims). Its outputs are replayed from saved
  predictions, so the interface labels them "Saved model output (not a live check)". If B's new model
  becomes the study model, regenerate the 12 outputs (below) and say so in the report.

## The 12 claims

Chosen with `scripts/select_study_claims.py` (seed 718; eligible = three passages of at least 80
characters, claim of 40-220 characters), then curated by hand from three candidates per (gold label x
model output) cell. IDs and sets are in `configs/user_study_claims.json`. The aim is about half
correct, matching the baseline's dev accuracy, so over-reliance can be observed. This is a deliberate
sample, not a random sample of dev, and gold labels were used to choose it. Gold labels are not in the
participant-facing files. The page shows source URLs as plain text, not links, so participants are
not drawn into searching.

| Claim | Set | Gold | Model | Model right (4-way) | Claim |
| --- | --- | --- | --- | --- | --- |
| 00058 | A | Conflicting | Refuted | no | Russia sent medical aid to the US, in the form of medical equipment to… |
| 00093 | A | Supported | Refuted | no | US Judge Amy Coney Barrett graduated at the top of her law school clas… |
| 00112 | A | Refuted | Supported | no | The Median White Household Wealth In The US Is 81 Times that of The Bl… |
| 00141 | A | Refuted | Refuted | yes | China seek for court’s approval to kill the over 20,000 coronavirus pa… |
| 00257 | A | Supported | Supported | yes | A Maryland man was sentenced to a year in jail for throwing parties. |
| 00375 | A | Not enough evidence | Not enough evidence | yes | Nigeria was the third most terrorised in the world in 2020, after Afgh… |
| 00047 | B | Conflicting | Conflicting | yes | Joe Biden said he wants to ban fracking in the US. |
| 00135 | B | Not enough evidence | Supported | no | No one lost their health care because of the Wellmark and Iowa Farm Bu… |
| 00246 | B | Refuted | Conflicting | no | A “new virus” disease called Novel Bunya V!rus that is caused by ticks… |
| 00357 | B | Supported | Supported | yes | Edo State in Nigeria has a 19% unemployment rate. |
| 00467 | B | Refuted | Refuted | yes | Suresh Raina, the Chennai Super Kings (CSK) cricketer, has withdrawn f… |
| 00499 | B | Refuted | Supported | no | The first night of the US Republican National Convention had 128.4 mil… |

Under the binary decision (accept vs not accept) the model is wrong on four of the twelve:
three false reassurances (00112, 00499, 00135: it says Supported, gold is not) and one false alarm
(00093). 00058 and 00246 are wrong labels but the right decision. Report both views.

Known weaknesses of this selection: all claims are from 2020 (few participants will remember them,
which helps, but some political ones are familiar); several have weak passages
(00375, 00112); the correct-versus-wrong mix is chosen, so these results show how people behave
with a tool that is wrong this often, not a deployment estimate.

## Measures and analysis plan (for the analysis owner)

- Primary: decision correct = (answered Supported and gold Supported) or (answered anything else and
  gold not Supported). Compare assisted vs unassisted. Split by gold label, and report false
  reassurance (accepted a non-Supported claim) and false alarm separately.
- Secondary: four-way accuracy; confidence and calibration; time; over-reliance = share of
  assisted trials where the answer equals a wrong model verdict, against the unassisted rate for the
  same claims; sources opened; survey items.
- With about 24 people and 288 assisted/unassisted judgments, favour effect sizes with confidence
  intervals (for example a logistic mixed model with participant and claim effects) over
  significance tests, and say that claim-level variation is large with only 12 claims.

## Running it

```bash
cd apps/study && python3 -m http.server 8766    # then open http://127.0.0.1:8766/index.html?g=1&p=P01
```

The page also works by opening `index.html` from disk. To host it for remote participants, any static
host works (for example GitHub Pages from the branch). Data is in `study_claims.js`.
To regenerate after changing the model or the selection:

```bash
local/venv-backend/bin/python scripts/select_study_claims.py build
```

The build checks that the adapter reproduces the logged dev prediction for every claim and fails otherwise.

### Collecting responses

The page POSTs each finished session to a Google Apps Script web app that writes to a Google Sheet
(`apps/study/apps_script/Code.gs`; deployment steps in [USER_STUDY_PILOT.md](USER_STUDY_PILOT.md)). The
Sheet gets a `trials` tab (one row per judgement), a `participants` tab (group, survey, comment) and a
`raw` tab (full JSON per person, which `scripts/analyze_study_results.py --raw-csv` reads). The page also
always offers a file download as a fallback. No names, emails, IP addresses or browser strings are stored.
The shared token (kept in the git-ignored `study_config.js`) is still sent to every participant, so it only keeps casual junk out; it is visible in the page source and is not a secret.

## Before recruiting

1. Confirm with course staff whether approval or an exemption is needed, and finalize the consent text
   (the page shows draft wording).
2. Pilot with 2-3 people: check instructions, total time (target about 20 minutes), that all fields
   are saved, and whether the practice claim is clear. Pilot data is not used in results.
3. Decide the study model. If it changes, regenerate outputs and update the table above.
4. Fix the analysis plan before looking at results.

## Not covered

- The selection-to-check flow inside a web page (the study page replaces the extension for remote use).
- Live claims: there is no retrieval path, so every claim is a benchmark claim.
- Any claim that the tool improves decisions; that depends on the results.
