# Interface and backend placement

This directory contains the prototype extension and development backend.
Use [SETUP.md](SETUP.md) for local serving or [COLAB_BACKEND.md](COLAB_BACKEND.md)
for the shared-Drive CPU runtime and private local connection. Code locations:

```text
apps/
  browser-extension/    Teammate A: browser client and results panel
  backend/              Teammate A: HTTP boundary and integration
  study/                Participant study page and Apps Script receiver
```

The local reader and hosted-provider adapters stay in shared Python code under
`src/verification/`; retrieval stays under `src/retrieval/`. The backend calls
those components instead of duplicating their model/evaluation logic inside the
extension. Teammates B and C supply adapters to A's common boundary.

Follow [the integration contract](../docs/INTEGRATION_CONTRACT.md) and
[A's task brief](../docs/tasks/TEAMMATE_A_INTERFACE.md). Declare frontend/backend
dependencies when actual implementations are added. Credentials remain on the
backend, and a mounted personal Drive is a development input location rather
than an assumed deployment filesystem.

The study page presents precomputed evidence and verdicts and does not require
the Colab backend. Follow [the study guide](../docs/USER_STUDY_DESIGN.md).
Copy `study/study_config.example.js` to ignored `study/study_config.js`
for your receiver URL/token. Never commit the real configuration or responses.
