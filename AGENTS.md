# AGENTS.md — how to work in this repository

This repository builds a **multilingual content-moderation API platform** (hate speech and harassment detection for English, Urdu and Roman Urdu; text, images and conversation threads). The approved architecture is **Option 3: API platform** from the project proposal.

Read this file first. Then read the documents in the order listed under "Read order".

## Read order

1. `docs/spec/00-overview.md` — what we are building and why
2. `docs/spec/01-architecture.md` — components, data flow, repository layout
3. `docs/spec/04-detector-interface.md` — the one interface every ML model implements
4. `docs/spec/02-api-contract.md` — every endpoint, schema and error
5. `docs/spec/03-data-model.md` — database tables
6. `docs/spec/14-roadmap-gates.md` — phases and exit criteria; find the current phase
7. The plan for the current phase in `docs/superpowers/plans/`

Only read the remaining spec files when your task touches that subsystem.

## Non-negotiable rules

- **Follow the plan for the current phase task by task.** Do not skip ahead to later phases. Do not add features the plan does not ask for (YAGNI).
- **Test first.** Every behaviour change starts with a failing test. Run the test, watch it fail, implement, run again, commit. No code without a test.
- **Small commits.** One task = one or more small commits. Use Conventional Commits: `feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`, `ci:`.
- **Never commit secrets or data.** `.env`, API keys, model weights, datasets and raw comments are git-ignored. Check `git status` before every commit.
- **Never commit raw user content to the repository.** Collected comments live only in `data/` (ignored) or the database.
- **Detectors are plug-ins.** New models implement `Detector` from `apps/api/moderation_api/detectors/base.py`. The API never imports a model class directly; it goes through the registry.
- **Every API response carries `model_version`.** No exceptions.
- **Public behaviour is defined by `docs/spec/02-api-contract.md`.** If code and spec disagree, fix the code, or change the spec in the same PR with a note explaining why.
- **Definition of done for a task:** tests pass locally (`make test`), lint passes (`make lint`), the plan checkbox is ticked, the commit is made.

## Tooling

| Area | Tool | Command |
| --- | --- | --- |
| Python API | Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2, Alembic | `cd apps/api && pip install -e ".[dev]"` |
| Tests | pytest | `make test` (from repo root) |
| Lint / format | ruff | `make lint` / `make fmt` |
| Database | Postgres 16 (Supabase in prod, Docker locally) | `docker compose up -d db` |
| ML training | PyTorch, transformers, datasets, scikit-learn, onnxruntime, optimum | `cd ml && pip install -e ".[dev]" && pip install --no-deps -e ../apps/api` (the ml package imports the API's stdlib-only normaliser) |
| Console | Next.js (App Router), TypeScript, Tailwind | `cd apps/console && npm run dev` |
| Load test | k6 | `make load` |
| CI | GitHub Actions | `.github/workflows/ci.yml` |

## Repository layout

```
AGENTS.md                      this file
Project-Proposal.pdf           approved proposal
proposal/                      proposal source (HTML)
docs/spec/                     subsystem specifications (source of truth)
docs/superpowers/plans/        executable, task-by-task plans per phase
apps/api/                      FastAPI service + detector plug-ins (Python)
apps/console/                  developer console (Next.js)
apps/extension/                Chrome extension showcase client (later phase)
ml/                            data scripts, training, evaluation, export (Python)
infra/                         docker-compose, k6 scripts, grafana dashboards
data/                          git-ignored: raw and processed datasets
.github/workflows/             CI
```

## When you are unsure

- Ambiguity in a task: re-read the relevant spec section; if still unclear, choose the simplest option that satisfies the test, and leave a one-line `# DECISION:` comment explaining it.
- A spec gap: add the missing detail to the spec file in the same PR, marked with `<!-- added during Phase N -->`.
- Do not invent datasets, metrics, numbers or URLs. If a value is unknown, say so in the PR description.
