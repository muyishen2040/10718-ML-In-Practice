# Team work plan

Updated December 3, 2026. The final integration branch
`chore/final-project-cleanup` combines the temporal revision and the three
teammate branches. See [FINAL_REPRODUCTION.md](FINAL_REPRODUCTION.md) for the
current entry points and [FINAL_RESULTS.md](FINAL_RESULTS.md) for results.

## Responsibilities

| Workstream | Code and guide | Final handoff |
| --- | --- | --- |
| A: interface | `apps/browser-extension/`, `apps/backend/`, `apps/study/`; [task brief](tasks/TEAMMATE_A_INTERFACE.md) | Extension/CPU setup, study page and receiver configuration, pilot procedure |
| B: local ML | `src/retrieval/`, `src/verification/`; [task brief](tasks/TEAMMATE_B_METHOD.md) | Model configurations, temporal result links, failed directions and limitations |
| C: hosted models | Hosted verifier and pilot scripts; [task brief](tasks/TEAMMATE_C_API.md) | Reproducible API runner, cache/resume behavior, cost limits and synthetic results |

The extension and participant study are distinct interfaces. The hosted adapter
is implemented, but a full official-dev API comparison is not established by its
synthetic smoke test. Implementation and completed evaluation must be distinguished.

## Shared inputs and evaluation

[TEAM_HANDOFF.md](TEAM_HANDOFF.md) gives Drive access and exact artifact paths.
[configs/team_evaluation.json](../configs/team_evaluation.json) is ready and binds
`trust_temporal_20261117_v1`, its manifest hash and Spring/Summer folds.
Use earlier fit data, validation for settings/cutoffs, and later evaluation
claims. The current pair-reader CLI supports this manifest. Archived portable
notebooks keep their original splits.

The main decision metric is Supported-versus-other balanced accuracy, with
conditional false reassurance and false alarm rates. Three passages is the
display budget. Keep the historical 500-dev comparison, temporal windows,
uncertainty readers and participant study populations separate.

## Return work

Use a new branch and owner-specific output directory. Submit a small PR plus
[an experiment update](team_updates/TEMPLATE.md) containing code version,
protocol/hash, exact inputs, model settings, complete/failed runs, metrics and
stable artifact links. Keep participant responses, weights and credentials out
of Git. Shared completed runs remain read-only references.

Historical task briefs preserve the original plans. Current implementation status
comes from executable code, the final guides and dated teammate updates.
Do not rewrite old negative results or treat a code merge as a new model result.
