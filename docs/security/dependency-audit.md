# Dependency audit and triage

Weekly `pip-audit` (API lock file) and `npm audit --omit=dev --audit-level=high` (console, extension) run in `.github/workflows/security.yml`. Every finding gets a row here. Decisions: **upgrade** (bump and regenerate the lock), **ignore** (add the id to `.github/security/pip-audit-ignore.txt` with the reason here), **not reachable** (the vulnerable code path is not used; say why).

Scope: `apps/api` is deployed; `apps/console` is deployed; `apps/extension` has no runtime dependencies; `ml/` is offline training tooling, never deployed, and is not audited in CI.

The lock (`apps/api/requirements.lock`) covers the base `dependencies` of `apps/api/pyproject.toml` only. The image extra (torch, torchvision, transformers, easyocr, pillow), installed by the `WITH_IMAGE` Docker build, and any other extra package are outside this lock and outside the weekly CI audit.

## Local run, 2026-12-15

Commands (from the repo root, tools in a throw-away venv under `data/tmp`):

- `pip-audit -r apps/api/requirements.lock --no-deps --disable-pip` (pip-audit 2.10.1): "No known vulnerabilities found", 59 packages checked, exit 0.
- `npm audit --omit=dev --json` in `apps/console`: 0 vulnerabilities at every severity, exit 0.
- `npm audit --omit=dev` in `apps/extension` (after Task 11 created its lock file): "found 0 vulnerabilities", exit 0. The package has no runtime dependencies, so `--omit=dev` audits nothing beyond the empty set; the dev tools (typescript, esbuild, vitest, jsdom, @types/*) were not audited by that command.
- Image extra, one-off: resolved with `uv pip compile pyproject.toml --extra image` for Linux / Python 3.12 (107 packages, including torch 2.15.0, transformers 5.27.1, easyocr 1.7.2, pillow 13.0.0) and audited with the same pip-audit flags: no known vulnerabilities. This is the PyPI resolution, not the CPU-index build the Docker image uses, so it is indicative only.

pip-audit queries the PyPI advisory database at run time; a clean result is a statement about that day only.

| date | component | package | installed | advisory | fixed in | decision | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-15 | apps/api | none found | n/a | n/a | n/a | n/a | done |
| 2026-12-15 | apps/console | none found | n/a | n/a | n/a | n/a | done |
| 2026-12-15 | apps/extension | none found | n/a | n/a | n/a | n/a | done |

## Owner follow-ups

- The lock was generated without Docker, with `uv pip compile --python-platform x86_64-unknown-linux-gnu --python-version 3.12` (`apps/api/scripts/lock.sh`). Installing the lock inside a Linux container was not tested. Run `pip install -r apps/api/requirements.lock` in `python:3.12-slim` once to confirm.
- The Docker image still installs from `pyproject.toml`, not the lock; switching the build to the lock is a deliberate deploy change for the owner.
