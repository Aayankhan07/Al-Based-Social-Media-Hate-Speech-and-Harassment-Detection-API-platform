# 15 — Team and workflow

## Roles (5–6 people; agents assist every role)

| role | owns | primary specs |
| --- | --- | --- |
| Text models and data | collection, labelling, guideline, langid, text fine-tuning, export | 05, 08, 12 |
| Image and meme model | OCR, CLIP fusion, meme labelling | 07 |
| Thread model | thread detector, session evaluation | 06 |
| Backend and deployment | API, DB, auth, rate limits, policy, migrations, Docker, CI, hosting, observability | 01, 02, 03, 04, 09, 11, 13 |
| Console and clients | console, docs page, evaluation page, review UI, extension | 10 |
| Evaluation and governance (shared, one coordinator) | benchmark, bias/robustness suites, model card, review process, ethics approval | 08, 09, 12, 13 |

## Git workflow

- `main` protected. Branch per task: `phaseN/<track>/<short-name>` (e.g. `phase1/c/onnx-detector`).
- Conventional Commits. Small PRs (ideally < 400 lines). PR template: what, why, how tested, spec section touched.
- One approving review required; the reviewer runs the tests locally or trusts CI only when the PR has no infra changes.
- Agents open PRs the same way; a human merges.

## Definition of done (task)

1. Failing test written first, then implementation, tests green.
2. `make lint` clean.
3. Spec updated if behaviour differs from spec (same PR).
4. Plan checkbox ticked in `docs/superpowers/plans/...`.
5. PR merged to `main` with CI green.

## Definition of done (phase)

All exit criteria in `14-roadmap-gates.md` ticked, each verified by someone other than the implementer, and a short `docs/phase-reports/phaseN.md` written: what shipped, numbers achieved, what was cut, what was learned.

## Working with agents

- Give the agent the task text from the plan verbatim plus `AGENTS.md`; it has no other context.
- Agents never merge, never change the spec silently, never commit data or secrets.
- Review agent PRs like human PRs; check that tests actually assert behaviour, not just run.
- When an agent reports that a step is impossible (missing dataset, missing credential), record the blocker in the plan file under the task and move to an independent task.

## Communication

- Weekly sync: progress against the current phase's exit criteria, blockers, next tasks.
- A `docs/decisions/` folder with one short ADR per significant choice (format: context, decision, consequences). First entries: ONNX serving, occlusion explanations, Postgres-only, Supabase Auth.
