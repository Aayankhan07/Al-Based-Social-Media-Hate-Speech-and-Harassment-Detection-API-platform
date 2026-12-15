# Moderation API — hate speech and harassment detection (en, ur, ur-Latn)

A REST API that classifies text (later images and threads) as hate, offensive, harassment or neutral, with a confidence score, target group, severity, recommended action and an explanation. See `docs/spec/00-overview.md`.

## Quickstart (local)

    make install                 # pip install -e apps/api[dev]
    make up                      # Postgres via Docker
    make migrate                 # alembic upgrade head
    cd apps/api
    python -m moderation_api.cli create-user --id u_local --email you@example.com
    python -m moderation_api.cli create-key --user-id u_local --name local --env test
    cd ../.. && make dev         # http://localhost:8000/docs

    curl -X POST localhost:8000/v1/moderate/text \
      -H "Authorization: Bearer mk_test_..." -H "content-type: application/json" \
      -d '{"text":"hello there"}'

No `make` (for example on Windows)? Run the command behind each target in `Makefile` directly.

## Tests and lint

    make test    # pytest with coverage gate 85 %
    make lint    # ruff

## Docker

    docker compose -f infra/docker-compose.yml up -d --build

## Layout and rules

See `AGENTS.md`. Current phase and exit criteria: `docs/spec/14-roadmap-gates.md`.

## Data and ethics

No datasets or user content are committed. See `docs/spec/13-privacy-security.md`.

## Release documents

- `docs/quickstart.md`: first request in 10 minutes
- `docs/model-card.md`: model card (generated from the evaluation metrics)
- `docs/security-review.md`: OWASP API Top 10 review
- `apps/extension/README.md`: Chrome extension demo client
- `docs/final-report.md`: final report (skeleton)
