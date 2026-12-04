# Misinformation Screening Assistant

CMU 10-718 project. Given a factual claim, the assistant retrieves up to three
evidence passages and predicts Supported, Refuted, Not Enough Evidence or
Conflicting Evidence. The user reviews the sources and makes the final decision.

## Start here

This checkout consolidates temporal evaluation, the browser extension, participant
study and teammate model tooling. The integration branch is
[`chore/final-project-cleanup`](https://github.com/muyishen2040/10718-ML-In-Practice/tree/chore/final-project-cleanup);
`main` has not yet received this integration.

| Goal | Guide |
| --- | --- |
| Reproduce the final report analyses | [Final reproduction guide](docs/FINAL_REPRODUCTION.md) |
| Read the findings and their limits | [Final results](docs/FINAL_RESULTS.md) |
| Access data, saved rankings and checkpoints | [Team handoff](docs/TEAM_HANDOFF.md) |
| Test the extension with saved models on Colab CPU | [Backend and extension setup](apps/COLAB_BACKEND.md) |
| Run the participant study page | [Study setup](docs/USER_STUDY_DESIGN.md) |
| Train or score chronological comparisons | [Evaluation protocol](docs/EVALUATION.md) |
| Find a script, notebook or dependency profile | [Scripts](scripts/README.md), [notebooks](notebooks/README.md), [requirements](requirements/README.md) |

Agents should read [AGENTS.md](AGENTS.md) and the [documentation map](docs/README.md).
Workstreams remain [A: interface](docs/tasks/TEAMMATE_A_INTERFACE.md),
[B: local ML](docs/tasks/TEAMMATE_B_METHOD.md) and
[C: API models](docs/tasks/TEAMMATE_C_API.md).

## Install and check

Use Python 3.11 or newer for the combined project. The lightweight environment
supports data preparation, BM25, logistic regression and offline tests:

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r requirements.txt
python -m pytest -q
```

Neural training needs the separate [reader environment](requirements/README.md).
Choose one dependency profile per runtime. Node.js 18 or newer runs the final
cached analyses and receiver checks without extra packages:

```bash
node --test tests/final_analysis.test.mjs
node tests/apps_script_receiver_check.js
```

## Data and evaluation

Code is in Git; data, saved rankings and model weights are in the
[shared Drive folder](https://drive.google.com/drive/folders/19tuNxxB1y9arSmLnrQcxRuPvDQBf6YeK).
Add a shortcut named `10718_averitec` to your own My Drive and mount it in Colab.
The active data root is:

```text
/content/drive/MyDrive/10718_averitec/v2_source_documents
```

Reuse saved rankings for verifier training. Full development retrieval processes
over 16 million passages; it is not required for cached analyses.
Write new outputs to your own run folder.

The primary offline metric is **Supported-versus-other balanced accuracy** with
at most three evidence passages. Retrieval uses URL-proxy Hit@3. Historical
comparisons use the same 500 official development claims, including 386 with
matched URL judgments. Development results are exploratory after repeated
inspection; the official test set remains untouched.

Two earlier-to-later windows inside official train are defined by
[configs/team_evaluation.json](configs/team_evaluation.json). Select models and
cutoffs on each window's validation partition before evaluating later claims.
The [evaluation guide](docs/EVALUATION.md) gives the manifest hash and commands.

## Repository layout

```text
apps/          Extension, CPU backend and participant study page
configs/       Evaluation release, study claim IDs and analysis provenance
docs/          Current guides, results, teammate updates and historical archive
notebooks/     CPU serving and reader reproduction; older notebooks in archive/
scripts/       Command-line entry points and final cached analyses
src/           Shared data, retrieval, verification and evaluation logic
tests/         Offline regression checks
requirements/  Separate dependency profiles
local/         Private notes, participant exports and drafts; ignored
outputs/       Generated predictions and checkpoints; ignored
```

Archived experiments are retained because runners and tests still use their
helpers. Portable notebooks preserve their experiment's source version; they
do not automatically include newer code or temporal splits. Never commit
credentials, participant responses, datasets or model weights.
