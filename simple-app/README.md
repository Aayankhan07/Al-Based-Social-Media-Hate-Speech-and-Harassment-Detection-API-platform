# Simple checker

One page: write text or add an image, press **Check**, get an answer (safe, offensive, harassment, hate speech or threat). English, Urdu and Roman Urdu. No accounts, keys, database or extension, and nothing that is checked gets stored.

- `web/`: the page. Same stack as `apps/console` (Next.js, React, TypeScript, Tailwind, shadcn/ui).
- `server/checker.py`: a small Python process that runs the models, because Next.js cannot. It reuses the detectors and rules from `apps/api`. Only the page's own server talks to it.

## Start it (Windows)

Double-click `start.cmd`, wait for "Ready", then open http://localhost:3200. Press Ctrl+C in the window to stop.

It needs Node.js, the Python environment of the main API with its image packages, and the model files:

    cd apps/api
    python -m venv .venv
    .venv\Scripts\pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev,image]"

| Model | Default folder | Other folder |
| --- | --- | --- |
| Text | `data/artifacts-phase2/text` | `TEXT_MODEL_PATH` |
| Image | `data/artifacts/image` | `IMAGE_MODEL_PATH` |
| Language | `data/artifacts-langid` | `LANGID_MODEL_PATH` |

The model files are not in git.

## Tests

    cd simple-app/server && ../../apps/api/.venv/Scripts/python -m pytest -q
    cd simple-app/web && npm test && npm run typecheck && npm run lint
    cd simple-app/web && E2E_PYTHON=../../apps/api/.venv/Scripts/python.exe npm run e2e

The browser tests use stand-in models (`CHECKER_STUB=1`), so they are fast and need no model files.

## Before putting it online

The checker has no login and no rate limit. Keep it on the loopback address and add a limit on the page's `/api/check` first.
