API=apps/api
PY=python

.PHONY: install test lint fmt up down dev migrate

install:
	cd $(API) && pip install -e ".[dev]"

test:
	cd $(API) && pytest --cov=moderation_api --cov-fail-under=85

lint:
	cd $(API) && ruff check . && ruff format --check .

fmt:
	cd $(API) && ruff format . && ruff check --fix .

up:
	docker compose -f infra/docker-compose.yml up -d db

down:
	docker compose -f infra/docker-compose.yml down

dev:
	cd $(API) && uvicorn moderation_api.main:app --reload --port 8000

migrate:
	cd $(API) && alembic upgrade head

ML=ml

.PHONY: ml-install ml-test

ml-install:
	cd $(ML) && pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu && pip install --no-deps -e ../$(API)

ml-test:
	cd $(ML) && ruff check . && pytest -q

API_BASE_URL ?= http://localhost:8000

.PHONY: load

load:
	k6 run -e API_BASE_URL=$(API_BASE_URL) -e API_KEY=$(API_KEY) infra/k6/text.js

.PHONY: drift-sample drift-record drift-history

drift-sample:
	cd $(ML) && python -m moderation_ml.eval.drift sample --out-root ../data/drift

drift-record:
	cd $(ML) && python -m moderation_ml.eval.drift record --dir ../data/drift/$(DATE)

drift-history:
	cd $(ML) && python -m moderation_ml.eval.drift history

.PHONY: obs replicas image-detector rollup-usage

obs:
	docker compose -f infra/docker-compose.yml --profile obs up -d prometheus grafana

replicas:
	RATE_LIMIT_BACKEND=postgres docker compose -f infra/docker-compose.yml --profile replicas up -d --build db api api-b

image-detector:
	docker compose -f infra/docker-compose.yml --profile image up -d --build image-detector

rollup-usage:
	cd $(API) \&\& python -m moderation_api.cli rollup-usage
