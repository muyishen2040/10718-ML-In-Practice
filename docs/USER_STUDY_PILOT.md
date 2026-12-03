# Running the study

Design and rationale: [USER_STUDY_DESIGN.md](USER_STUDY_DESIGN.md).

## Main study (`study-1.1`, four arms)

Arm 4 (claim + own web search) was added on 2026-11-29 after six participants. The receiver was redeployed as
version 3 of the same deployment (same URL and token); it still accepts `study-1.0` submissions from the old
zip for arms 1-3, so participants who already have it need nothing new. Arm-4 codes need the new zip: the old
page only accepts arms 1-3. A `lookup` header was added to column N of `trials`; tested with `T04-4` and
`T05-1`, then cleared.

1. **Receiver, once.** Done on 2026-11-26: Sheet `10718_Study_v1` (owner's gmail account), standalone Apps Script
   project with `SHEET_ID` set to that Sheet, token created by running `setupToken()`, deployed as web app
   "study-1.0 receiver" (execute as owner, access Anyone). To redo it: paste the current
   `apps/study/apps_script/Code.gs`, set `SHEET_ID` if the project is not bound to the Sheet, run `setupToken()`
   once and copy the logged token, then deploy (steps below). The pilot's deployment runs older code and
   rejects main-study submissions.
2. **Local config.** Put the new web-app URL and token in `apps/study/study_config.js` (git-ignored).
3. **Test.** Open `apps/study/index.html`, use test codes `T01-1`, `T02-2`, `T03-3`, check the Sheet (15 rows in
   `trials` per run), then clear the test rows (keep row 1). Done on 2026-11-26: all three saved, then cleared.
   If a browser has opened the page before, force-reload so it picks up the new `study_config.js`.
4. **Package.** `zip -r local/claimcheck_study.zip apps/study -x "apps/study/apps_script/*" "apps/study/__pycache__/*" "apps/study/study_config.example.js"`.
   Share it only with recruiters and participants; it contains the receiver URL and token.
5. **Codes.** Since 2026-11-29 use `configs/user_study_codes_v2.csv` in its `order`, skipping used codes. Each
   recruiter keeps their v1 range plus the arm-4 codes inserted into it (runs of whole blocks of four). Hand them out in order,
   one per participant, never reused. Keep any list linking codes to names private, outside the Sheet and git.
   If someone drops out, do not reuse the code; take the next one.
6. **Participants** unzip, open `apps/study/index.html` in Chrome or Safari, type their code, and finish in
   15-25 minutes. No searching in arms 1-3; arm 4 may search in another tab. If the last screen does not say "saved", they download their answers and send the file.
7. **Check** progress any time: download the Sheet's `raw` tab as CSV and run
   `python3 scripts/analyze_study_v1.py --raw-csv raw.csv`.

# Pilot run (within-subject, done 2026-11-17 to 19)

Kept for the record; the current page runs the main study.

### Before you start

1. Pick participants who have not seen the claims, and give each a code `P01-<group>`
   (for example `P01-1`, `P02-2`, `P03-3`; the number after the dash is the group, 1-4).
   Use different groups for the pilot people, so that both block orders and both claim sets get tried.
2. Give them the page, either way:
   - Zip and send: `zip -r local/claimcheck_study.zip apps/study -x "apps/study/apps_script/*" "apps/study/__pycache__/*" "apps/study/study_config.example.js"`. The zip includes your `study_config.js`, so their answers reach your Sheet. Send it only to the people you recruit. They unzip it, open
     `index.html` in Chrome or Safari, and type their code on the first screen.
   - Or sit next to them and use your own laptop with the link
     `index.html?g=1&p=P01` (open from disk, or `cd apps/study && python3 -m http.server 8766`).
3. Tell them: about 20 minutes, no searching, there are no trick questions, a made-up practice claim comes first.

### What to watch for

- Do they understand the four answer options? Do they hesitate between "Not enough evidence" and "Conflicting"?
- Do they find and open the sources? Do they read the caution line about the model?
- Is anything confusing in the instructions, the block-change screen or the survey?
- Total time (target about 20 minutes). Any claim that took far longer than the rest.
- Does it work on their browser and screen size, including a phone if you expect that?
- Ask afterwards: what did you think the tool was? Did you trust it? What would you change?

## Receiving data in a Google Sheet (one-time setup, about 10 minutes)

Do this before the pilot if you want results to arrive automatically. Without it, people can still send you the
downloaded file (see "After they finish").

1. Create a new Google Sheet (any name). Open **Extensions > Apps Script**, delete the sample code, paste in all of
   `apps/study/apps_script/Code.gs`, and save.
2. In the Apps Script editor open **Project Settings > Script properties > Add script property**:
   name `STUDY_TOKEN`, value any short random string (for example `pilot-k3x9`). Save.
3. **Deploy > New deployment > Web app.** Execute as: **Me**. Who has access: **Anyone**. Deploy, authorize when
   asked, and copy the web app URL (ends in `/exec`).
4. Open that URL in a browser. You should see `{"ok":true,"participants":0,"trials":0}`.
5. Copy `apps/study/study_config.example.js` to `apps/study/study_config.js` (git-ignored, so the URL and token are
   never committed) and fill in `SUBMIT_URL` with the URL and `TOKEN` with the same string as `STUDY_TOKEN`.
6. Test with your own full run (code `P00-1`). The last screen should say the answers were saved, and the Sheet
   should show 12 rows in `trials`, one in `participants`, one in `raw`. Delete the test rows afterwards, or
   ignore participant `P00`.
7. If you change `Code.gs` later, use **Deploy > Manage deployments > Edit > New version**, otherwise the old
   code keeps running.

The last screen tells the participant whether the answer was saved, sent but unconfirmed, rejected or failed.
In the last three cases they download the file as a fallback. The same submission sent twice is stored once.

Anyone who has the web app URL and the token can write rows; do not post them publicly. Rows contain a participant
code, group, answers, timings and the survey, nothing identifying.

Check the data any time: in the Sheet, **File > Download > CSV** on the `raw` tab, then

```bash
python3 scripts/analyze_study_results.py --raw-csv raw.csv --csv all.csv
```

## After they finish

If the Sheet is not set up, they click "Download my answers" on the last screen and send you the file
`claimcheck_<code>.json`. Put the files in one folder and run:

```bash
python3 scripts/analyze_study_results.py path/to/folder --csv path/to/folder/all.csv
```

It marks each file OK or BAD (missing trials, wrong condition for the group, no answer, no survey),
joins gold labels from `local/baseline/final_dev_predictions.jsonl` (needs the shared baseline file),
and writes one row per judgement. With 2-3 people the printed summary is only a pipeline check.

## Decide after the pilot

- Wording changes to instructions or the consent text.
- Whether 12 claims is the right length.
- Whether to replace any claim (too familiar, confusing evidence).
- Whether the Google Sheet receiver worked for everyone (compare the number of rows to the number of people).
