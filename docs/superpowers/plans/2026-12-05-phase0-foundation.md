# Phase 0 — Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A running FastAPI moderation service with the full request pipeline (auth, rate limit, validation, stub detector, policy, logging, problem+json errors), Postgres schema with migrations, Docker Compose, CI and a README — so Phase 1 only has to swap the stub detector for the real model.

**Architecture:** One Python package `moderation_api` under `apps/api/`. Detectors are plug-ins behind `Detector` (`docs/spec/04-detector-interface.md`), resolved by `DetectorRegistry` from settings. The API never imports a concrete detector. The public contract is `docs/spec/02-api-contract.md`; the data model is `docs/spec/03-data-model.md`.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, pydantic-settings, SQLAlchemy 2, Alembic, psycopg 3, python-ulid, pytest, httpx, ruff, Docker, GitHub Actions, Postgres 16.

## Global Constraints

- Python `>=3.12`; line length 100; ruff rules `E,F,I,B,UP`.
- Every response from `/v1/moderate/*` carries `request_id`, `model_version`, `latency_ms`, `created_at`.
- Errors are RFC 9457 `application/problem+json` with `type`, `title`, `status`, `detail`, `instance`, `request_id`.
- Labels: exactly `hate | offensive | harassment | neutral`.
- API key format `mk_<live|test>_<32 base62>`; stored as SHA-256 hex + 11-char prefix; compared with `hmac.compare_digest`.
- Default rate limit 60/min per key; 429 carries `Retry-After`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`.
- Limits: text ≤ 10,000 chars (413), language ∈ `auto|en|ur|ur-Latn` (422 otherwise).
- Raw text persisted only when `api_keys.store_inputs = true`; `input_hash` always.
- Tests must not need network. Unit tests run on SQLite in-memory; CI additionally runs them on Postgres via `TEST_DATABASE_URL`.
- Coverage ≥ 85% (`--cov-fail-under=85`).
- All commands below run from `apps/api/` unless stated.

---

## File structure (created by this plan)

```
.gitignore                                   (exists)
Makefile
.github/workflows/ci.yml
README.md
infra/docker-compose.yml
apps/api/
  pyproject.toml
  .env.example
  Dockerfile
  alembic.ini
  moderation_api/
    __init__.py            package version
    settings.py            Settings (pydantic-settings), get_settings()
    ids.py                 new_id(prefix) -> "req_01J..."
    main.py                create_app(), module-level app
    errors.py              ApiError, problem+json handlers
    auth.py                key generation/verification, require_api_key dependency
    ratelimit.py           TokenBucketLimiter, rate_limit dependency
    langid.py              heuristic detect_language()
    normalize.py           normalize() (identity in Phase 0, keeps the seam)
    policy.py              decide()
    lexicons/threat.txt
    schemas/common.py      Decision, Explanation, Span
    schemas/moderate.py    TextModerationRequest/Response
    schemas/feedback.py
    schemas/usage.py
    detectors/base.py      Label, DetectorInput/Output, Detector protocol
    detectors/stub.py      StubTextDetector
    detectors/registry.py  DetectorRegistry, run_with_timeout
    db/base.py             Base
    db/models.py           User, ApiKey, RequestRecord, Feedback, ReviewItem, ModelVersion
    db/session.py          engine/session factory, get_db
    db/migrations/         alembic env + versions/
    services/logging.py    record_request()
    routers/health.py routers/moderate.py routers/feedback.py routers/usage.py
    cli.py                 create-user, create-key
  tests/
    conftest.py
    test_health.py test_settings.py test_detectors.py test_policy.py
    test_moderate_text.py test_errors.py test_db_models.py test_auth.py
    test_ratelimit.py test_logging.py test_feedback.py test_usage.py test_cli.py
```

---

### Task 1: Repository scaffold, package, lint, first test, CI

**Files:**
- Create: `apps/api/pyproject.toml`, `apps/api/moderation_api/__init__.py`, `apps/api/tests/__init__.py`, `apps/api/tests/test_smoke.py`, `Makefile`, `.github/workflows/ci.yml`

**Interfaces:**
- Produces: importable package `moderation_api` with `__version__ = "0.1.0"`; `make test`, `make lint`, `make fmt` from repo root.

- [x] **Step 1: Initialise git (repo root)**

```bash
git init -b main
git add .gitignore AGENTS.md docs proposal Project-Proposal.pdf
git commit -m "docs: proposal, specs and agent instructions"
```

- [x] **Step 2: Write `apps/api/pyproject.toml`**

```toml
[project]
name = "moderation-api"
version = "0.1.0"
description = "Multilingual hate speech and harassment moderation API"
requires-python = ">=3.12"
dependencies = [
  "fastapi>=0.115",
  "uvicorn[standard]>=0.30",
  "pydantic>=2.8",
  "pydantic-settings>=2.4",
  "sqlalchemy>=2.0",
  "alembic>=1.13",
  "psycopg[binary]>=3.2",
  "python-ulid>=2.7",
  "python-multipart>=0.0.9",
]

[project.optional-dependencies]
dev = ["pytest>=8", "pytest-cov>=5", "httpx>=0.27", "ruff>=0.6"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["moderation_api*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]

[tool.coverage.run]
source = ["moderation_api"]
omit = ["moderation_api/db/migrations/*"]
```

- [x] **Step 3: Write the package and a failing smoke test**

`apps/api/moderation_api/__init__.py`:
```python
__version__ = "0.1.0"
```

`apps/api/tests/__init__.py`: empty file.

`apps/api/tests/test_smoke.py`:
```python
import moderation_api


def test_version():
    assert moderation_api.__version__ == "0.1.0"
```

- [x] **Step 4: Install and run**

```bash
cd apps/api
python -m venv .venv && . .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```
Expected: `1 passed`.

- [x] **Step 5: Write `Makefile` (repo root)**

```makefile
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
```

- [x] **Step 6: Write CI `.github/workflows/ci.yml`**

```yaml
name: ci
on:
  push: { branches: [main] }
  pull_request:
jobs:
  api:
    runs-on: ubuntu-latest
    services:
      postgres:
        image: postgres:16-alpine
        env: { POSTGRES_PASSWORD: postgres, POSTGRES_DB: moderation_test }
        ports: ["5432:5432"]
        options: >-
          --health-cmd "pg_isready -U postgres" --health-interval 5s
          --health-timeout 5s --health-retries 10
    defaults: { run: { working-directory: apps/api } }
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12", cache: pip }
      - run: pip install -e ".[dev]"
      - run: ruff check . && ruff format --check .
      - run: pytest --cov=moderation_api --cov-fail-under=85
      - name: tests on postgres
        env:
          TEST_DATABASE_URL: postgresql+psycopg://postgres:postgres@localhost:5432/moderation_test
        run: pytest -q
```

- [x] **Step 7: Lint and commit**

```bash
cd apps/api && ruff format . && ruff check .
cd ../.. && git add apps/api Makefile .github && git commit -m "chore: scaffold moderation-api package, lint, CI"
```

---

### Task 2: Settings and app factory with `/health`

**Files:**
- Create: `apps/api/moderation_api/settings.py`, `apps/api/moderation_api/main.py`, `apps/api/moderation_api/routers/__init__.py`, `apps/api/moderation_api/routers/health.py`, `apps/api/.env.example`
- Test: `apps/api/tests/test_settings.py`, `apps/api/tests/test_health.py`, `apps/api/tests/conftest.py`

**Interfaces:**
- Produces: `Settings` fields exactly as listed in `docs/spec/11-infra-devops-observability.md`; `get_settings() -> Settings`; `create_app(settings: Settings | None = None) -> FastAPI`; `app.state.settings`.

- [x] **Step 1: Failing tests**

`tests/test_settings.py`:
```python
from moderation_api.settings import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.text_detector == "stub"
    assert s.rate_limit_default_per_min == 60
    assert s.max_text_chars == 10000
    assert s.require_detectors == "text"


def test_env_override(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_DEFAULT_PER_MIN", "5")
    assert Settings(_env_file=None).rate_limit_default_per_min == 5
```

`tests/conftest.py` (first version; grows later):
```python
import pytest
from fastapi.testclient import TestClient

from moderation_api.main import create_app
from moderation_api.settings import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", text_detector="stub")


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    return TestClient(app)
```

`tests/test_health.py`:
```python
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body
```

- [x] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_settings.py tests/test_health.py
```
Expected: FAIL `ModuleNotFoundError: moderation_api.settings`.

- [x] **Step 3: Implement settings**

`moderation_api/settings.py`:
```python
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    log_level: str = "INFO"
    git_sha: str = "dev"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/moderation"

    text_detector: str = "stub"
    text_model_path: str = "./artifacts/text"
    image_detector: str = "none"
    image_model_path: str = "./artifacts/image"
    image_detector_url: str = ""
    thread_detector: str = "none"
    langid_detector: str = "heuristic"
    langid_model_path: str = "./artifacts/langid"
    require_detectors: str = "text"
    detector_timeout_s: float = 5.0
    image_detector_timeout_s: float = 15.0
    onnx_threads: int = 2

    rate_limit_default_per_min: int = 60
    rate_limit_backend: str = "memory"
    max_text_chars: int = 10000
    max_image_bytes: int = 5 * 1024 * 1024
    max_thread_messages: int = 200
    review_sample_rate: float = 0.01
    enforce_active_version: bool = False
    input_retention_days: int = 30
    cors_origins: str = "http://localhost:3000"
    supabase_url: str = ""
    supabase_jwt_secret: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

`apps/api/.env.example`: one line per field above in `UPPER_SNAKE=default` form, e.g.
```
ENV=dev
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/moderation
TEXT_DETECTOR=stub
TEXT_MODEL_PATH=./artifacts/text
IMAGE_DETECTOR=none
THREAD_DETECTOR=none
LANGID_DETECTOR=heuristic
REQUIRE_DETECTORS=text
DETECTOR_TIMEOUT_S=5
RATE_LIMIT_DEFAULT_PER_MIN=60
MAX_TEXT_CHARS=10000
REVIEW_SAMPLE_RATE=0.01
CORS_ORIGINS=http://localhost:3000
INPUT_RETENTION_DAYS=30
```

- [x] **Step 4: Implement app factory and health router**

`moderation_api/routers/__init__.py`: empty.

`moderation_api/routers/health.py`:
```python
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/health")
def health(request: Request) -> JSONResponse:
    settings = request.app.state.settings
    registry = getattr(request.app.state, "registry", None)
    statuses = registry.health() if registry else {}
    required = [d for d in settings.require_detectors.split(",") if d]
    ok = all(statuses.get(d) == "ok" for d in required)
    body = {"status": "ok" if ok else "degraded", "detectors": statuses, "version": settings.git_sha}
    return JSONResponse(body, status_code=200 if ok else 503)
```

`moderation_api/main.py`:
```python
from fastapi import FastAPI

from moderation_api.routers import health
from moderation_api.settings import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Moderation API", version="1.0.0")
    app.state.settings = settings
    app.include_router(health.router)
    return app


app = create_app()
```

- [x] **Step 5: Run tests**

`pytest tests/test_settings.py tests/test_health.py` → `test_health_ok` still FAILS (503, no registry). That is expected until Task 3. `test_settings` passes. Temporarily mark: add `@pytest.mark.xfail(reason="registry arrives in Task 3", strict=True)` to `test_health_ok`.

- [x] **Step 6: Commit**

```bash
ruff format . && ruff check .
git add -A && git commit -m "feat(api): settings, app factory, /health"
```

---

### Task 3: Detector interface, stub detector, registry

**Files:**
- Create: `moderation_api/detectors/__init__.py`, `moderation_api/detectors/base.py`, `moderation_api/detectors/stub.py`, `moderation_api/detectors/registry.py`
- Modify: `moderation_api/main.py`
- Test: `tests/test_detectors.py`; remove xfail in `tests/test_health.py`

**Interfaces:**
- Produces (exact, used by every later task): `Label`, `LABELS`, `TargetGroup`, `Span`, `Region`, `Explanation`, `DetectorInput`, `ThreadMessage`, `DetectorOutput`, `Detector` (Protocol) per `docs/spec/04-detector-interface.md`; `StubTextDetector()` with `version="text-stub-0.0.1"`; `DetectorRegistry(settings)` with `load_all()`, `get(name)`, `health()`, `validate_output(out)`; `run_with_timeout(detector, inp, timeout_s) -> DetectorOutput` raising `DetectorTimeout`.

- [x] **Step 1: Failing tests**

`tests/test_detectors.py`:
```python
import pytest

from moderation_api.detectors.base import LABELS, DetectorInput
from moderation_api.detectors.registry import DetectorRegistry, DetectorTimeout, run_with_timeout
from moderation_api.detectors.stub import StubTextDetector
from moderation_api.settings import Settings


def test_stub_neutral():
    d = StubTextDetector()
    d.load()
    out = d.predict(DetectorInput(text="hello there", normalized_text="hello there"))
    assert out.label == "neutral"
    assert set(out.scores) == set(LABELS)
    assert abs(sum(out.scores.values()) - 1) < 0.01
    assert out.model_version == "text-stub-0.0.1"
    assert out.explanation.spans == []


def test_stub_hate_span():
    d = StubTextDetector()
    d.load()
    out = d.predict(DetectorInput(text="you stubhate people", normalized_text="you stubhate people"))
    assert out.label == "hate"
    assert out.scores["hate"] == 0.9
    assert out.explanation.spans[0].text == "stubhate"
    assert out.explanation.spans[0].start == 4
    assert out.explanation.spans[0].end == 12


def test_registry_loads_stub():
    reg = DetectorRegistry(Settings(_env_file=None, text_detector="stub"))
    reg.load_all()
    assert reg.get("text").version == "text-stub-0.0.1"
    assert reg.health() == {"text": "ok", "image": "missing", "thread": "missing"}


def test_registry_unknown():
    reg = DetectorRegistry(Settings(_env_file=None, text_detector="nope"))
    with pytest.raises(ValueError):
        reg.load_all()


def test_validate_output_rejects_bad_sum():
    from moderation_api.detectors.base import DetectorOutput, Explanation

    reg = DetectorRegistry(Settings(_env_file=None))
    bad = DetectorOutput(
        label="hate",
        scores={"hate": 0.9, "offensive": 0.9, "harassment": 0.0, "neutral": 0.0},
        explanation=Explanation(method="none"),
        model_version="x",
    )
    with pytest.raises(ValueError):
        reg.validate_output(bad)


def test_run_with_timeout():
    class Slow:
        name = "text"
        version = "slow"

        def load(self): ...

        def predict(self, inp):
            import time

            time.sleep(0.3)
            return StubTextDetector().predict(inp)

        def predict_batch(self, inps):
            return [self.predict(i) for i in inps]

        def health(self):
            return True

    with pytest.raises(DetectorTimeout):
        run_with_timeout(Slow(), DetectorInput(text="x", normalized_text="x"), timeout_s=0.05)
```

- [x] **Step 2: Run, expect import errors**

`pytest tests/test_detectors.py` → FAIL `ModuleNotFoundError`.

- [x] **Step 3: Implement `detectors/base.py`**

```python
from typing import Literal, Protocol

from pydantic import BaseModel, Field

Label = Literal["hate", "offensive", "harassment", "neutral"]
LABELS: tuple[Label, ...] = ("hate", "offensive", "harassment", "neutral")

TargetGroup = Literal[
    "religion",
    "ethnicity",
    "nationality",
    "gender",
    "sexual_orientation",
    "disability",
    "caste",
    "political",
    "other",
]


class Span(BaseModel):
    start: int
    end: int
    text: str
    weight: float = Field(ge=0.0, le=1.0)


class Region(BaseModel):
    x: float
    y: float
    w: float
    h: float
    weight: float = Field(ge=0.0, le=1.0)


class Explanation(BaseModel):
    method: str
    spans: list[Span] = []
    regions: list[Region] = []
    normalized_text: str | None = None


class ThreadMessage(BaseModel):
    id: str
    author_id: str
    text: str
    reply_to: str | None = None
    timestamp: str | None = None


class DetectorInput(BaseModel):
    text: str | None = None
    normalized_text: str | None = None
    language: str | None = None
    image: bytes | None = None
    caption: str | None = None
    messages: list[ThreadMessage] | None = None


class DetectorOutput(BaseModel):
    label: Label
    scores: dict[Label, float]
    target_groups: list[TargetGroup] = []
    explanation: Explanation
    model_version: str
    language: str | None = None
    extra: dict = {}


class Detector(Protocol):
    name: str
    version: str

    def load(self) -> None: ...
    def predict(self, inp: DetectorInput) -> DetectorOutput: ...
    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]: ...
    def health(self) -> bool: ...
```

- [x] **Step 4: Implement `detectors/stub.py`**

```python
import re

from moderation_api.detectors.base import (
    DetectorInput,
    DetectorOutput,
    Explanation,
    Label,
    Span,
)

_TRIGGERS: dict[str, Label] = {
    "stubhate": "hate",
    "stubharass": "harassment",
    "stuboffend": "offensive",
}


class StubTextDetector:
    name = "text"
    version = "text-stub-0.0.1"

    def __init__(self) -> None:
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def health(self) -> bool:
        return self._loaded

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        text = inp.text or ""
        for word, label in _TRIGGERS.items():
            m = re.search(re.escape(word), text, flags=re.IGNORECASE)
            if m:
                scores = {"hate": 0.0, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1}
                scores[label] = 0.9
                span = Span(start=m.start(), end=m.end(), text=m.group(0), weight=1.0)
                return DetectorOutput(
                    label=label,
                    scores=scores,
                    target_groups=["other"] if label == "hate" else [],
                    explanation=Explanation(method="stub", spans=[span], normalized_text=text),
                    model_version=self.version,
                    language=inp.language,
                )
        return DetectorOutput(
            label="neutral",
            scores={"hate": 0.01, "offensive": 0.01, "harassment": 0.01, "neutral": 0.97},
            explanation=Explanation(method="none", normalized_text=text),
            model_version=self.version,
            language=inp.language,
        )

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]
```

- [x] **Step 5: Implement `detectors/registry.py`**

```python
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout

from moderation_api.detectors.base import LABELS, Detector, DetectorInput, DetectorOutput
from moderation_api.settings import Settings

_KNOWN = ("text", "image", "thread")


class DetectorTimeout(Exception):
    pass


class DetectorRegistry:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._detectors: dict[str, Detector] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="detector")

    def load_all(self) -> None:
        s = self._settings
        if s.text_detector == "stub":
            from moderation_api.detectors.stub import StubTextDetector

            det: Detector = StubTextDetector()
        elif s.text_detector == "onnx":
            from moderation_api.detectors.text_onnx import OnnxTextDetector

            det = OnnxTextDetector(s.text_model_path, threads=s.onnx_threads)
        else:
            raise ValueError(f"unknown TEXT_DETECTOR={s.text_detector!r}")
        det.load()
        self._detectors["text"] = det
        # image and thread detectors are registered in Phases 5 and 4.

    def get(self, name: str) -> Detector:
        return self._detectors[name]

    def has(self, name: str) -> bool:
        return name in self._detectors

    def health(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for name in _KNOWN:
            d = self._detectors.get(name)
            if d is None:
                out[name] = "missing"
            else:
                out[name] = "ok" if d.health() else "error"
        return out

    @staticmethod
    def validate_output(out: DetectorOutput) -> None:
        if set(out.scores) != set(LABELS):
            raise ValueError("scores must contain all four labels")
        if abs(sum(out.scores.values()) - 1.0) >= 0.01:
            raise ValueError("scores must sum to 1")
        if max(out.scores, key=out.scores.get) != out.label:
            raise ValueError("label must be argmax of scores")

    def run(self, name: str, inp: DetectorInput, timeout_s: float) -> DetectorOutput:
        out = run_with_timeout(self.get(name), inp, timeout_s, pool=self._pool)
        self.validate_output(out)
        return out


def run_with_timeout(
    detector: Detector,
    inp: DetectorInput,
    timeout_s: float,
    pool: ThreadPoolExecutor | None = None,
) -> DetectorOutput:
    own = pool is None
    pool = pool or ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(detector.predict, inp)
    try:
        return fut.result(timeout=timeout_s)
    except FutTimeout as e:
        raise DetectorTimeout(f"{detector.name} exceeded {timeout_s}s") from e
    finally:
        if own:
            pool.shutdown(wait=False, cancel_futures=True)
```

`detectors/__init__.py`: empty.

- [x] **Step 6: Wire registry into `main.py`**

Replace `create_app` body:
```python
from moderation_api.detectors.registry import DetectorRegistry

def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Moderation API", version="1.0.0")
    app.state.settings = settings
    registry = DetectorRegistry(settings)
    registry.load_all()
    app.state.registry = registry
    app.include_router(health.router)
    return app
```

Remove the `xfail` from `tests/test_health.py` and add:
```python
def test_health_reports_detectors(client):
    assert client.get("/health").json()["detectors"]["text"] == "ok"
```

- [x] **Step 7: Run all tests → pass; commit**

```bash
pytest && ruff format . && ruff check .
git add -A && git commit -m "feat(api): detector interface, stub detector, registry with timeout"
```

---

### Task 4: Policy engine

**Files:**
- Create: `moderation_api/policy.py`, `moderation_api/lexicons/threat.txt`
- Test: `tests/test_policy.py`

**Interfaces:**
- Produces: `PolicyDecision(policy_category, severity, recommended_action, needs_review)` (pydantic) and `decide(label, scores, target_groups, normalized_text, *, sample_hit: bool = False) -> PolicyDecision` implementing the tables in `docs/spec/09-review-governance.md`.

- [x] **Step 1: Failing tests**

`tests/test_policy.py`:
```python
import pytest

from moderation_api.policy import decide


def s(**kw):
    base = {"hate": 0.0, "offensive": 0.0, "harassment": 0.0, "neutral": 0.0}
    base.update(kw)
    return base


def test_neutral():
    d = decide("neutral", s(neutral=0.97), [], "hi")
    assert (d.policy_category, d.severity, d.recommended_action, d.needs_review) == (
        "none", "none", "allow", False)


@pytest.mark.parametrize("conf,sev,act", [(0.65, "low", "allow"), (0.8, "medium", "flag")])
def test_offensive(conf, sev, act):
    d = decide("offensive", s(offensive=conf, neutral=1 - conf), [], "damn")
    assert d.policy_category == "profanity"
    assert (d.severity, d.recommended_action) == (sev, act)


def test_hate_critical_dehumanisation():
    d = decide("hate", s(hate=0.9, neutral=0.1), ["religion"], "they are vermin")
    assert d.policy_category == "dehumanisation"
    assert d.severity == "critical"
    assert d.recommended_action == "remove"
    assert d.needs_review is True


def test_hate_high_slur():
    d = decide("hate", s(hate=0.7, neutral=0.3), ["religion"], "slur word")
    assert (d.policy_category, d.severity, d.recommended_action) == ("slur", "high", "limit")


def test_threat_lexicon_overrides_to_critical():
    d = decide("harassment", s(harassment=0.7, neutral=0.3), [], "i will kill you")
    assert d.policy_category == "threat"
    assert d.severity == "critical"
    assert d.recommended_action == "remove"


def test_low_confidence_escalates_and_reviews():
    d = decide("harassment", s(harassment=0.5, neutral=0.5), [], "whatever")
    assert d.recommended_action == "escalate"
    assert d.needs_review is True


def test_sampled_review():
    d = decide("neutral", s(neutral=0.97), [], "hi", sample_hit=True)
    assert d.needs_review is True
```

- [x] **Step 2: Run → FAIL (module missing)**

- [x] **Step 3: Implement**

`moderation_api/lexicons/threat.txt`:
```
kill
kill you
die
should die
i will find you
maar do
maar dunga
qatal
jaan se maar
مار دو
قتل
جان سے مار
```

`moderation_api/policy.py`:
```python
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from moderation_api.detectors.base import Label, TargetGroup

Severity = Literal["none", "low", "medium", "high", "critical"]
Action = Literal["allow", "flag", "limit", "remove", "escalate"]
Category = Literal[
    "threat", "slur", "dehumanisation", "incitement", "targeted_abuse", "profanity", "none"
]

_LEXICON_PATH = Path(__file__).parent / "lexicons" / "threat.txt"
_THREAT_TERMS: tuple[str, ...] = tuple(
    line.strip().lower()
    for line in _LEXICON_PATH.read_text(encoding="utf-8").splitlines()
    if line.strip()
)


class PolicyDecision(BaseModel):
    policy_category: Category
    severity: Severity
    recommended_action: Action
    needs_review: bool


def _has_threat(text: str) -> bool:
    t = text.lower()
    return any(term in t for term in _THREAT_TERMS)


def _category(label: Label, conf: float, targets: list[TargetGroup], threat: bool) -> Category:
    if label == "neutral":
        return "none"
    if label == "offensive":
        return "profanity"
    if threat:
        return "threat"
    if label == "harassment":
        return "targeted_abuse"
    if targets:
        return "dehumanisation" if conf >= 0.85 else "slur"
    return "slur"


def _severity(label: Label, conf: float, category: Category) -> Severity:
    if category == "threat":
        return "critical"
    if label == "neutral":
        return "none"
    if label == "offensive":
        return "low" if conf < 0.7 else "medium"
    if label == "harassment":
        return "medium" if conf < 0.6 else "high"
    if conf < 0.6:
        return "medium"
    if conf < 0.85:
        return "high"
    return "critical"


_ACTION: dict[Severity, Action] = {
    "none": "allow",
    "low": "allow",
    "medium": "flag",
    "high": "limit",
    "critical": "remove",
}


def decide(
    label: Label,
    scores: dict[Label, float],
    target_groups: list[TargetGroup],
    normalized_text: str,
    *,
    sample_hit: bool = False,
) -> PolicyDecision:
    conf = scores[label]
    threat = label != "neutral" and _has_threat(normalized_text)
    category = _category(label, conf, target_groups, threat)
    severity = _severity(label, conf, category)
    action: Action = _ACTION[severity]
    if label != "neutral" and 0.4 <= conf < 0.6:
        action = "escalate"
    needs_review = (
        action in ("escalate", "remove")
        or (label != "neutral" and conf < 0.6)
        or sample_hit
    )
    return PolicyDecision(
        policy_category=category,
        severity=severity,
        recommended_action=action,
        needs_review=needs_review,
    )
```

Add to `pyproject.toml` so the lexicon ships in the package:
```toml
[tool.setuptools.package-data]
moderation_api = ["lexicons/*.txt"]
```

- [x] **Step 4: Run → pass; commit**

```bash
pytest tests/test_policy.py && git add -A && git commit -m "feat(api): policy engine (category, severity, action, review)"
```

---

### Task 5: Language heuristic, normaliser seam, ids

**Files:**
- Create: `moderation_api/langid.py`, `moderation_api/normalize.py`, `moderation_api/ids.py`
- Test: `tests/test_langid.py`, `tests/test_ids.py`

**Interfaces:**
- Produces: `detect_language(text: str) -> Literal["en","ur","ur-Latn"]`; `normalize(text: str) -> str` (identity in Phase 0; Phase 2 replaces the body and adds `OffsetMap` without changing the signature used here); `new_id(prefix: str) -> str` returning `f"{prefix}_{ULID}"`.

- [x] **Step 1: Failing tests**

`tests/test_langid.py`:
```python
from moderation_api.langid import detect_language


def test_urdu_script():
    assert detect_language("یہ ایک جملہ ہے") == "ur"


def test_roman_urdu():
    assert detect_language("yeh kya hai bhai tum kahan ho") == "ur-Latn"


def test_english():
    assert detect_language("this is a plain english sentence") == "en"
```

`tests/test_ids.py`:
```python
from moderation_api.ids import new_id


def test_new_id_format():
    rid = new_id("req")
    assert rid.startswith("req_") and len(rid) == 4 + 26
    assert new_id("req") != rid
```

- [x] **Step 2: Run → FAIL**

- [x] **Step 3: Implement**

`moderation_api/langid.py`:
```python
import re
from typing import Literal

Lang = Literal["en", "ur", "ur-Latn"]

_ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_UR_LATN_STOP = {
    "hai", "nahi", "kya", "mein", "tum", "yeh", "woh", "ke", "ki", "ka",
    "aur", "bhi", "ho", "hain", "se", "ko", "ne", "bhai", "kahan", "kyun",
}


def detect_language(text: str) -> Lang:
    letters = _LETTER.findall(text)
    if letters:
        arabic = len(_ARABIC.findall(text))
        if arabic / len(letters) >= 0.3:
            return "ur"
    words = re.findall(r"[a-z]+", text.lower())
    hits = sum(1 for w in words if w in _UR_LATN_STOP)
    if hits >= 2:
        return "ur-Latn"
    return "en"
```

`moderation_api/normalize.py`:
```python
def normalize(text: str) -> str:
    """Phase 0: identity. Phase 2 implements NFKC, zero-width removal, leetspeak,
    Roman Urdu folding and an OffsetMap (docs/spec/05-text-detector.md)."""
    return text
```

`moderation_api/ids.py`:
```python
from ulid import ULID


def new_id(prefix: str) -> str:
    return f"{prefix}_{ULID()}"
```

- [x] **Step 4: Run → pass; commit**

```bash
pytest && git add -A && git commit -m "feat(api): language heuristic, normaliser seam, ULID ids"
```

---

### Task 6: Schemas and `POST /v1/moderate/text` (no auth yet)

**Files:**
- Create: `moderation_api/schemas/__init__.py`, `moderation_api/schemas/common.py`, `moderation_api/schemas/moderate.py`, `moderation_api/routers/moderate.py`
- Modify: `moderation_api/main.py`
- Test: `tests/test_moderate_text.py`

**Interfaces:**
- Produces: `Decision`, `ExplanationOut`, `SpanOut` (`schemas/common.py`); `TextModerationRequest(text, language="auto", context=None)`, `TextModerationResponse(request_id, model_version, language_detected, decision, explanation, latency_ms, created_at)`; router `moderate.router` mounted at `/v1`.
- Consumes: `DetectorRegistry.run`, `policy.decide`, `detect_language`, `normalize`, `new_id`.

- [x] **Step 1: Failing tests**

`tests/test_moderate_text.py`:
```python
def test_text_neutral(client):
    r = client.post("/v1/moderate/text", json={"text": "hello friend"})
    assert r.status_code == 200
    b = r.json()
    assert b["request_id"].startswith("req_")
    assert b["model_version"] == "text-stub-0.0.1"
    assert b["language_detected"] == "en"
    d = b["decision"]
    assert d["label"] == "neutral"
    assert d["recommended_action"] == "allow"
    assert d["severity"] == "none"
    assert d["confidence"] == d["scores"]["neutral"]
    assert b["explanation"]["method"] == "none"
    assert isinstance(b["latency_ms"], int)
    assert b["created_at"].endswith("Z")


def test_text_hate_with_span(client):
    r = client.post("/v1/moderate/text", json={"text": "you stubhate people", "language": "en"})
    b = r.json()
    assert b["decision"]["label"] == "hate"
    assert b["decision"]["severity"] == "critical"
    assert b["decision"]["recommended_action"] == "remove"
    assert b["decision"]["needs_review"] is True
    assert b["explanation"]["spans"][0]["text"] == "stubhate"


def test_language_passthrough(client):
    r = client.post("/v1/moderate/text", json={"text": "salam", "language": "ur-Latn"})
    assert r.json()["language_detected"] == "ur-Latn"
```

- [x] **Step 2: Run → FAIL 404**

- [x] **Step 3: Implement schemas**

`schemas/__init__.py`: empty.

`schemas/common.py`:
```python
from pydantic import BaseModel, Field

from moderation_api.detectors.base import Label, TargetGroup
from moderation_api.policy import Action, Category, Severity


class SpanOut(BaseModel):
    start: int
    end: int
    text: str
    weight: float


class RegionOut(BaseModel):
    x: float
    y: float
    w: float
    h: float
    weight: float


class ExplanationOut(BaseModel):
    method: str
    spans: list[SpanOut] = Field(default_factory=list)
    regions: list[RegionOut] = Field(default_factory=list)
    normalized_text: str | None = None


class Decision(BaseModel):
    label: Label
    scores: dict[Label, float]
    confidence: float
    target_groups: list[TargetGroup]
    policy_category: Category
    severity: Severity
    recommended_action: Action
    needs_review: bool
```

`schemas/moderate.py`:
```python
from pydantic import BaseModel, Field

from moderation_api.schemas.common import Decision, ExplanationOut

LANGUAGES = ("auto", "en", "ur", "ur-Latn")


class TextModerationRequest(BaseModel):
    text: str = Field(min_length=1)
    language: str = "auto"
    context: dict | None = None


class TextModerationResponse(BaseModel):
    request_id: str
    model_version: str
    language_detected: str
    decision: Decision
    explanation: ExplanationOut
    latency_ms: int
    created_at: str
```

- [x] **Step 4: Implement the router**

`routers/moderate.py`:
```python
from datetime import UTC, datetime
from time import perf_counter

from fastapi import APIRouter, Request

from moderation_api.detectors.base import DetectorInput
from moderation_api.ids import new_id
from moderation_api.langid import detect_language
from moderation_api.normalize import normalize
from moderation_api.policy import decide
from moderation_api.schemas.common import Decision, ExplanationOut
from moderation_api.schemas.moderate import TextModerationRequest, TextModerationResponse

router = APIRouter(prefix="/v1")


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@router.post("/moderate/text", response_model=TextModerationResponse)
def moderate_text(body: TextModerationRequest, request: Request) -> TextModerationResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry
    t0 = perf_counter()
    request_id = new_id("req")

    lang = body.language if body.language != "auto" else detect_language(body.text)
    normalized = normalize(body.text)
    out = registry.run(
        "text",
        DetectorInput(text=body.text, normalized_text=normalized, language=lang),
        settings.detector_timeout_s,
    )
    pol = decide(out.label, out.scores, out.target_groups, normalized)
    decision = Decision(
        label=out.label,
        scores=out.scores,
        confidence=out.scores[out.label],
        target_groups=out.target_groups,
        **pol.model_dump(),
    )
    explanation = ExplanationOut(**out.explanation.model_dump())
    latency_ms = int((perf_counter() - t0) * 1000)
    return TextModerationResponse(
        request_id=request_id,
        model_version=out.model_version,
        language_detected=lang,
        decision=decision,
        explanation=explanation,
        latency_ms=latency_ms,
        created_at=_now_iso(),
    )
```

In `main.py` add `from moderation_api.routers import health, moderate` and `app.include_router(moderate.router)`.

- [x] **Step 5: Run → pass; commit**

```bash
pytest && ruff format . && ruff check .
git add -A && git commit -m "feat(api): POST /v1/moderate/text with stub detector and policy"
```

---

### Task 7: Problem+json errors, 413 and 422 paths

**Files:**
- Create: `moderation_api/errors.py`
- Modify: `moderation_api/main.py`, `moderation_api/routers/moderate.py`
- Test: `tests/test_errors.py`

**Interfaces:**
- Produces: `class ApiError(Exception)` with `status: int`, `type: str`, `title: str`, `detail: str`, `headers: dict`; `register_error_handlers(app)`; every error response has content type `application/problem+json` and body `{type, title, status, detail, instance, request_id, errors?}`; `request.state.request_id` set by `RequestIdMiddleware` for every request.

- [x] **Step 1: Failing tests**

`tests/test_errors.py`:
```python
def _assert_problem(r, status, type_):
    assert r.status_code == status
    assert r.headers["content-type"].startswith("application/problem+json")
    b = r.json()
    assert b["status"] == status
    assert b["type"].endswith("/" + type_)
    assert b["instance"] == "/v1/moderate/text"
    assert b["request_id"].startswith("req_")
    return b


def test_validation_error(client):
    b = _assert_problem(client.post("/v1/moderate/text", json={}), 400, "validation_error")
    assert b["errors"][0]["loc"] == ["body", "text"]


def test_payload_too_large(client, settings):
    big = "a" * (settings.max_text_chars + 1)
    _assert_problem(client.post("/v1/moderate/text", json={"text": big}), 413, "payload_too_large")


def test_unsupported_language(client):
    _assert_problem(
        client.post("/v1/moderate/text", json={"text": "hi", "language": "fr"}),
        422,
        "unsupported_language",
    )


def test_detector_timeout_503(app, client, monkeypatch):
    from moderation_api.detectors.registry import DetectorTimeout

    def boom(*a, **k):
        raise DetectorTimeout("slow")

    monkeypatch.setattr(app.state.registry, "run", boom)
    _assert_problem(client.post("/v1/moderate/text", json={"text": "hi"}), 503, "detector_unavailable")


def test_unexpected_500(app, client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(app.state.registry, "run", boom)
    client.raise_server_exceptions = False
    b = _assert_problem(client.post("/v1/moderate/text", json={"text": "hi"}), 500, "internal_error")
    assert "kaboom" not in b["detail"]
```

- [x] **Step 2: Run → FAIL**

`pytest tests/test_errors.py` → FAIL (`ModuleNotFoundError: moderation_api.errors`, 200 instead of 413, etc.).

- [x] **Step 3: Implement `errors.py`**

```python
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from moderation_api.detectors.registry import DetectorTimeout
from moderation_api.ids import new_id

ERROR_BASE = "https://docs.moderation-api.local/errors"

_TITLES = {
    "validation_error": "Request validation failed",
    "unauthorized": "Missing or invalid API key",
    "key_revoked": "API key revoked",
    "payload_too_large": "Payload too large",
    "unsupported_media_type": "Unsupported media type",
    "unsupported_language": "Unsupported language",
    "rate_limited": "Rate limit exceeded",
    "not_found": "Not found",
    "internal_error": "Internal server error",
    "detector_unavailable": "Detector unavailable",
}


class ApiError(Exception):
    def __init__(self, status: int, type_: str, detail: str, headers: dict | None = None):
        self.status = status
        self.type = type_
        self.title = _TITLES.get(type_, type_)
        self.detail = detail
        self.headers = headers or {}


def problem(request: Request, status: int, type_: str, detail: str, **extra) -> JSONResponse:
    rid = getattr(request.state, "request_id", None) or new_id("req")
    body = {
        "type": f"{ERROR_BASE}/{type_}",
        "title": _TITLES.get(type_, type_),
        "status": status,
        "detail": detail,
        "instance": request.url.path,
        "request_id": rid,
        **extra,
    }
    return JSONResponse(body, status_code=status, media_type="application/problem+json")


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        resp = problem(request, exc.status, exc.type, exc.detail)
        for k, v in exc.headers.items():
            resp.headers[k] = v
        return resp

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        errors = [
            {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()
        ]
        return problem(request, 400, "validation_error", "Body failed validation", errors=errors)

    @app.exception_handler(DetectorTimeout)
    async def _timeout(request: Request, exc: DetectorTimeout):
        return problem(request, 503, "detector_unavailable", str(exc))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        return problem(request, 500, "internal_error", "Unexpected error; quote request_id")
```

- [x] **Step 4: Request-id middleware and wiring**

`main.py` additions:
```python
from starlette.middleware.base import BaseHTTPMiddleware

from moderation_api.errors import register_error_handlers
from moderation_api.ids import new_id


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        request.state.request_id = new_id("req")
        response = await call_next(request)
        response.headers["X-Request-Id"] = request.state.request_id
        return response
```
Inside `create_app`, after `app = FastAPI(...)`: `app.add_middleware(RequestIdMiddleware)` and `register_error_handlers(app)`.

`routers/moderate.py`: replace `request_id = new_id("req")` with `request_id = request.state.request_id`; add before language detection:
```python
    if len(body.text) > settings.max_text_chars:
        raise ApiError(413, "payload_too_large", f"text exceeds {settings.max_text_chars} characters")
    if body.language not in LANGUAGES:
        raise ApiError(422, "unsupported_language", "language must be one of auto, en, ur, ur-Latn")
```
Imports: `from moderation_api.errors import ApiError` and `LANGUAGES` from `moderation_api.schemas.moderate`.

- [x] **Step 5: Run → pass; commit**

```bash
pytest && ruff format . && ruff check .
git add -A && git commit -m "feat(api): problem+json errors, request ids, 413/422/503/500"
```

---

### Task 8: Database models, session, Alembic migration

**Files:**
- Create: `moderation_api/db/__init__.py`, `moderation_api/db/base.py`, `moderation_api/db/models.py`, `moderation_api/db/session.py`, `apps/api/alembic.ini`, `moderation_api/db/migrations/env.py`, `moderation_api/db/migrations/versions/<generated>_initial.py`
- Modify: `tests/conftest.py`, `moderation_api/main.py`
- Test: `tests/test_db_models.py`

**Interfaces:**
- Produces: ORM classes `User, ApiKey, RequestRecord, Feedback, ReviewItem, ModelVersion` matching `docs/spec/03-data-model.md` (Phase 0 subset); `make_engine(url)`, `make_session_factory(engine)`, `get_db` FastAPI dependency yielding a `Session`; `app.state.engine`, `app.state.session_factory`.

- [x] **Step 1: Failing test**

`tests/test_db_models.py`:
```python
from moderation_api.db.models import ApiKey, RequestRecord, User


def test_create_key_and_request(db):
    u = User(id="u_test", email="t@example.com", role="developer")
    k = ApiKey(id="key_1", user_id=u.id, name="dev", environment="test",
               prefix="mk_test_abc", key_hash="x" * 64)
    db.add_all([u, k])
    db.commit()
    r = RequestRecord(id="req_1", api_key_id=k.id, endpoint="text", model_version="v",
                      language_requested="auto", language_detected="en", label="neutral",
                      scores={"neutral": 1.0}, confidence=1.0, target_groups=[],
                      policy_category="none", severity="none", recommended_action="allow",
                      needs_review=False, explanation={}, input_hash="h", latency_ms=1)
    db.add(r)
    db.commit()
    assert db.get(RequestRecord, "req_1").api_key.prefix == "mk_test_abc"
    assert k.rate_limit_per_min == 60 and k.store_inputs is True
```

- [x] **Step 2: Run → FAIL** (`fixture 'db' not found`, then import errors).

- [x] **Step 3: Implement models and session**

`db/__init__.py`: empty.

`db/base.py`:
```python
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
```

`db/models.py`:
```python
from datetime import datetime

from sqlalchemy import (
    JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from moderation_api.db.base import Base


def _ts():
    return mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    email: Mapped[str] = mapped_column(String, unique=True)
    role: Mapped[str] = mapped_column(String, default="developer")
    created_at: Mapped[datetime] = _ts()


class ApiKey(Base):
    __tablename__ = "api_keys"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    name: Mapped[str] = mapped_column(String)
    environment: Mapped[str] = mapped_column(String)
    prefix: Mapped[str] = mapped_column(String, unique=True, index=True)
    key_hash: Mapped[str] = mapped_column(String)
    rate_limit_per_min: Mapped[int] = mapped_column(Integer, default=60)
    store_inputs: Mapped[bool] = mapped_column(Boolean, default=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = _ts()
    user: Mapped[User] = relationship()


class RequestRecord(Base):
    __tablename__ = "requests"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    api_key_id: Mapped[str] = mapped_column(ForeignKey("api_keys.id"))
    endpoint: Mapped[str] = mapped_column(String)
    model_version: Mapped[str] = mapped_column(String, index=True)
    language_requested: Mapped[str] = mapped_column(String)
    language_detected: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)
    scores: Mapped[dict] = mapped_column(JSON)
    confidence: Mapped[float] = mapped_column(Float)
    target_groups: Mapped[list] = mapped_column(JSON)
    policy_category: Mapped[str] = mapped_column(String)
    severity: Mapped[str] = mapped_column(String)
    recommended_action: Mapped[str] = mapped_column(String)
    needs_review: Mapped[bool] = mapped_column(Boolean)
    explanation: Mapped[dict] = mapped_column(JSON)
    input_hash: Mapped[str] = mapped_column(String)
    input_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_blob_uri: Mapped[str | None] = mapped_column(String, nullable=True)
    context: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = _ts()
    api_key: Mapped[ApiKey] = relationship()

    __table_args__ = (
        Index("ix_requests_key_created", "api_key_id", "created_at"),
        Index("ix_requests_review_created", "needs_review", "created_at"),
    )


class Feedback(Base):
    __tablename__ = "feedback"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"))
    api_key_id: Mapped[str] = mapped_column(ForeignKey("api_keys.id"))
    correct_label: Mapped[str] = mapped_column(String)
    correct_target_groups: Mapped[list | None] = mapped_column(JSON, nullable=True)
    note: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = _ts()


class ReviewItem(Base):
    __tablename__ = "review_items"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), unique=True)
    reason: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String, default="pending")
    reviewer_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    final_label: Mapped[str | None] = mapped_column(String, nullable=True)
    final_target_groups: Mapped[list | None] = mapped_column(JSON, nullable=True)
    reviewer_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    second_reviewer_id: Mapped[str | None] = mapped_column(String, nullable=True)
    second_label: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = _ts()


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    detector: Mapped[str] = mapped_column(String)
    version: Mapped[str] = mapped_column(String, unique=True)
    artifact_uri: Mapped[str] = mapped_column(String)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    training_data_hash: Mapped[str] = mapped_column(String, default="")
    status: Mapped[str] = mapped_column(String, default="candidate")
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = _ts()
```

`db/session.py`:
```python
from collections.abc import Iterator

from fastapi import Request
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
    return create_engine(url, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db(request: Request) -> Iterator[Session]:
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()
```

`main.py`, inside `create_app` after `app.state.settings = settings`:
```python
    engine = make_engine(settings.database_url)
    app.state.engine = engine
    app.state.session_factory = make_session_factory(engine)
```

- [x] **Step 4: Test fixtures on SQLite (Postgres in CI via `TEST_DATABASE_URL`)**

Replace `tests/conftest.py`:
```python
import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from moderation_api.db.base import Base
from moderation_api.main import create_app
from moderation_api.settings import Settings

TEST_DB = os.environ.get("TEST_DATABASE_URL", "sqlite+pysqlite:///:memory:")


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", text_detector="stub", database_url=TEST_DB)


@pytest.fixture
def app(settings):
    app = create_app(settings)
    Base.metadata.drop_all(app.state.engine)
    Base.metadata.create_all(app.state.engine)
    yield app
    Base.metadata.drop_all(app.state.engine)


@pytest.fixture
def db(app) -> Session:
    s = app.state.session_factory()
    yield s
    s.close()


@pytest.fixture
def client(app):
    return TestClient(app)
```

- [ ] **Step 5: Alembic** <!-- Phase 0 run: migration generated on SQLite (no Docker); `alembic upgrade head` on Postgres 16 still to verify -->

```bash
cd apps/api
alembic init moderation_api/db/migrations
```
Edit `alembic.ini`: set `script_location = moderation_api/db/migrations`; delete the `sqlalchemy.url` line.

Replace `moderation_api/db/migrations/env.py`:
```python
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from moderation_api.db import models  # noqa: F401  (registers tables)
from moderation_api.db.base import Base
from moderation_api.settings import get_settings

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)
config.set_main_option("sqlalchemy.url", get_settings().database_url)
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
```

Start a local Postgres (compose file arrives in Task 13; until then):
```bash
docker run -d --name modb -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=moderation -p 5432:5432 postgres:16-alpine
alembic revision --autogenerate -m "initial"
alembic upgrade head
docker exec modb psql -U postgres -d moderation -c "\dt"
```
Expected tables: `users, api_keys, requests, feedback, review_items, model_versions, alembic_version`.

- [x] **Step 6: Run tests → pass; commit (include the generated migration)**

```bash
pytest && ruff format . && ruff check .
git add -A && git commit -m "feat(db): SQLAlchemy models, session, initial Alembic migration"
```

---

### Task 9: API keys — generation, CLI, auth dependency

**Files:**
- Create: `moderation_api/auth.py`, `moderation_api/cli.py`
- Modify: `moderation_api/routers/moderate.py`, `tests/conftest.py`, `tests/test_moderate_text.py`, `tests/test_errors.py`
- Test: `tests/test_auth.py`, `tests/test_cli.py`

**Interfaces:**
- Produces: `generate_key(environment) -> (full_key, prefix, sha256_hex)`; `hash_key(key) -> str`; `ApiKeyContext(id, prefix, rate_limit_per_min, store_inputs)` (frozen dataclass); dependency `require_api_key(request, db) -> ApiKeyContext` raising `ApiError(401, "unauthorized" | "key_revoked")`; CLI `python -m moderation_api.cli create-user --id U --email E [--role R]` and `create-key --user-id U --name N --env test|live` printing the key once.
- Test fixtures `api_key` (plaintext key) and `auth` (headers dict).

- [x] **Step 1: Failing tests**

`tests/test_auth.py`:
```python
import hmac

from moderation_api.auth import generate_key, hash_key


def test_generate_key_format():
    key, prefix, h = generate_key("test")
    assert key.startswith("mk_test_") and len(key) == len("mk_test_") + 32
    assert prefix == key[:11]
    assert hmac.compare_digest(h, hash_key(key))
    assert generate_key("test")[0] != key


def test_missing_header_401(client):
    r = client.post("/v1/moderate/text", json={"text": "hi"})
    assert r.status_code == 401 and r.json()["type"].endswith("/unauthorized")


def test_bad_key_401(client):
    r = client.post("/v1/moderate/text", json={"text": "hi"},
                    headers={"Authorization": "Bearer mk_test_" + "x" * 32})
    assert r.status_code == 401


def test_revoked_key_401(client, db, api_key):
    from datetime import UTC, datetime

    from moderation_api.db.models import ApiKey

    k = db.query(ApiKey).one()
    k.revoked_at = datetime.now(UTC)
    db.commit()
    r = client.post("/v1/moderate/text", json={"text": "hi"},
                    headers={"Authorization": f"Bearer {api_key}"})
    assert r.status_code == 401 and r.json()["type"].endswith("/key_revoked")


def test_valid_key_200(client, auth):
    assert client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).status_code == 200
```

`tests/test_cli.py`:
```python
from moderation_api.cli import main


def test_cli_creates_user_and_key(app, capsys, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["create-user", "--id", "u_cli", "--email", "cli@example.com"])
    main(["create-key", "--user-id", "u_cli", "--name", "dev", "--env", "test"])
    assert "mk_test_" in capsys.readouterr().out
```

Append to `tests/conftest.py`:
```python
@pytest.fixture
def api_key(db) -> str:
    from moderation_api.auth import generate_key
    from moderation_api.db.models import ApiKey, User

    key, prefix, h = generate_key("test")
    db.add(User(id="u_test", email="t@example.com"))
    db.add(ApiKey(id="key_test", user_id="u_test", name="t", environment="test",
                  prefix=prefix, key_hash=h))
    db.commit()
    return key


@pytest.fixture
def auth(api_key) -> dict:
    return {"Authorization": f"Bearer {api_key}"}
```

Update every `client.post("/v1/moderate/text", ...)` in `test_moderate_text.py` and `test_errors.py` to pass `headers=auth` (add `auth` to those test signatures). `test_validation_error` etc. now authenticate first; the 401 cases live only in `test_auth.py`.

- [x] **Step 2: Run → FAIL**

- [x] **Step 3: Implement `auth.py`**

```python
import hashlib
import hmac
import secrets
import string
from dataclasses import dataclass

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from moderation_api.db.models import ApiKey
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError

_ALPHABET = string.ascii_letters + string.digits
PREFIX_LEN = 11


def generate_key(environment: str) -> tuple[str, str, str]:
    if environment not in ("live", "test"):
        raise ValueError("environment must be live or test")
    secret = "".join(secrets.choice(_ALPHABET) for _ in range(32))
    key = f"mk_{environment}_{secret}"
    return key, key[:PREFIX_LEN], hash_key(key)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True)
class ApiKeyContext:
    id: str
    prefix: str
    rate_limit_per_min: int
    store_inputs: bool


def require_api_key(request: Request, db: Session = Depends(get_db)) -> ApiKeyContext:
    header = request.headers.get("authorization", "")
    if not header.startswith("Bearer mk_"):
        raise ApiError(401, "unauthorized", "Authorization: Bearer <api key> required")
    key = header.removeprefix("Bearer ").strip()
    row = db.query(ApiKey).filter(ApiKey.prefix == key[:PREFIX_LEN]).one_or_none()
    if row is None or not hmac.compare_digest(row.key_hash, hash_key(key)):
        raise ApiError(401, "unauthorized", "Invalid API key")
    if row.revoked_at is not None:
        raise ApiError(401, "key_revoked", "This API key has been revoked")
    return ApiKeyContext(row.id, row.prefix, row.rate_limit_per_min, row.store_inputs)
```

- [x] **Step 4: Implement `cli.py`**

```python
import argparse
import sys

from moderation_api.auth import generate_key
from moderation_api.db.models import ApiKey, User
from moderation_api.db.session import make_engine, make_session_factory
from moderation_api.ids import new_id
from moderation_api.settings import get_settings


def _session_factory():
    return make_session_factory(make_engine(get_settings().database_url))


def create_user(args) -> None:
    with _session_factory()() as db:
        db.merge(User(id=args.id, email=args.email, role=args.role))
        db.commit()
    print(f"user {args.id} ready")


def create_key(args) -> None:
    key, prefix, h = generate_key(args.env)
    with _session_factory()() as db:
        db.add(ApiKey(id=new_id("key"), user_id=args.user_id, name=args.name,
                      environment=args.env, prefix=prefix, key_hash=h))
        db.commit()
    print("API key (shown once):")
    print(key)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="moderation_api.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("create-user")
    u.add_argument("--id", required=True)
    u.add_argument("--email", required=True)
    u.add_argument("--role", default="developer")
    u.set_defaults(fn=create_user)
    k = sub.add_parser("create-key")
    k.add_argument("--user-id", required=True)
    k.add_argument("--name", required=True)
    k.add_argument("--env", choices=["live", "test"], default="test")
    k.set_defaults(fn=create_key)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
```

- [x] **Step 5: Wire the dependency**

`routers/moderate.py` signature becomes:
```python
def moderate_text(
    body: TextModerationRequest,
    request: Request,
    key: ApiKeyContext = Depends(require_api_key),
) -> TextModerationResponse:
```

- [x] **Step 6: Run → pass; commit**

```bash
pytest && ruff format . && ruff check .
git add -A && git commit -m "feat(api): API key generation, CLI, bearer auth dependency"
```

---

### Task 10: Rate limiting

**Files:**
- Create: `moderation_api/ratelimit.py`
- Modify: `moderation_api/main.py`, `moderation_api/routers/moderate.py`
- Test: `tests/test_ratelimit.py`

**Interfaces:**
- Produces: `TokenBucketLimiter(clock=time.monotonic)` with `check(key_id, per_min) -> (allowed: bool, remaining: int, retry_after_s: int)`; dependency `rate_limit(request, response, key=Depends(require_api_key)) -> ApiKeyContext` raising `ApiError(429, "rate_limited", headers={"Retry-After": ...})`; success responses carry `X-RateLimit-Limit` and `X-RateLimit-Remaining`; `app.state.limiter`.

- [x] **Step 1: Failing tests**

`tests/test_ratelimit.py`:
```python
from moderation_api.ratelimit import TokenBucketLimiter


def test_bucket_allows_then_blocks():
    t = [0.0]
    lim = TokenBucketLimiter(clock=lambda: t[0])
    for i in range(3):
        ok, remaining, _ = lim.check("k", per_min=3)
        assert ok and remaining == 2 - i
    ok, remaining, retry = lim.check("k", per_min=3)
    assert not ok and remaining == 0 and retry >= 1
    t[0] += 20.0  # one token refills every 20 s at 3/min
    assert lim.check("k", per_min=3)[0]


def test_429_and_headers(client, auth, db):
    from moderation_api.db.models import ApiKey

    k = db.query(ApiKey).one()
    k.rate_limit_per_min = 2
    db.commit()
    r1 = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    assert r1.headers["X-RateLimit-Limit"] == "2" and r1.headers["X-RateLimit-Remaining"] == "1"
    client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    r3 = client.post("/v1/moderate/text", json={"text": "a"}, headers=auth)
    assert r3.status_code == 429
    assert r3.json()["type"].endswith("/rate_limited")
    assert int(r3.headers["Retry-After"]) >= 1
```

- [x] **Step 2: Run → FAIL**

- [x] **Step 3: Implement `ratelimit.py`**

```python
import math
import threading
import time
from collections.abc import Callable

from fastapi import Depends, Request, Response

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.errors import ApiError


class TokenBucketLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._state: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_ts)

    def check(self, key_id: str, per_min: int) -> tuple[bool, int, int]:
        rate = per_min / 60.0
        now = self._clock()
        with self._lock:
            tokens, last = self._state.get(key_id, (float(per_min), now))
            tokens = min(float(per_min), tokens + (now - last) * rate)
            if tokens >= 1.0:
                tokens -= 1.0
                self._state[key_id] = (tokens, now)
                return True, int(tokens), 0
            self._state[key_id] = (tokens, now)
            return False, 0, max(1, math.ceil((1.0 - tokens) / rate))


def rate_limit(
    request: Request,
    response: Response,
    key: ApiKeyContext = Depends(require_api_key),
) -> ApiKeyContext:
    limiter: TokenBucketLimiter = request.app.state.limiter
    allowed, remaining, retry = limiter.check(key.id, key.rate_limit_per_min)
    response.headers["X-RateLimit-Limit"] = str(key.rate_limit_per_min)
    response.headers["X-RateLimit-Remaining"] = str(remaining)
    if not allowed:
        raise ApiError(
            429,
            "rate_limited",
            f"{key.rate_limit_per_min} requests per minute allowed for this key",
            headers={
                "Retry-After": str(retry),
                "X-RateLimit-Limit": str(key.rate_limit_per_min),
                "X-RateLimit-Remaining": "0",
            },
        )
    return key
```

`main.py`: `app.state.limiter = TokenBucketLimiter()`.
`routers/moderate.py`: `key: ApiKeyContext = Depends(rate_limit)`.

- [x] **Step 4: Run → pass; commit**

```bash
pytest && git add -A && git commit -m "feat(api): per-key token bucket rate limiting with headers"
```

---

### Task 11: Persist requests and create review items

**Files:**
- Create: `moderation_api/services/__init__.py`, `moderation_api/services/logging.py`
- Modify: `moderation_api/routers/moderate.py`
- Test: `tests/test_logging.py`

**Interfaces:**
- Produces: `sample_hit(request_id, rate) -> bool` (deterministic); `review_reason(decision, sampled) -> str | None` returning `severe | low_confidence | sampled | None`; `record_request(db, *, request_id, key, endpoint, language_requested, language_detected, out, decision, input_text, context, latency_ms, reason) -> None`.

- [x] **Step 1: Failing tests**

`tests/test_logging.py`:
```python
from moderation_api.db.models import RequestRecord, ReviewItem
from moderation_api.services.logging import sample_hit


def test_request_row_written(client, auth, db):
    r = client.post("/v1/moderate/text", json={"text": "hello", "context": {"platform": "yt"}},
                    headers=auth)
    rid = r.json()["request_id"]
    row = db.get(RequestRecord, rid)
    assert row.endpoint == "text" and row.label == "neutral"
    assert row.input_text == "hello" and len(row.input_hash) == 64
    assert row.context == {"platform": "yt"}
    assert row.needs_review == r.json()["decision"]["needs_review"]
    assert db.query(ReviewItem).count() == 0


def test_store_inputs_false_hides_text(client, auth, db):
    from moderation_api.db.models import ApiKey

    k = db.query(ApiKey).one()
    k.store_inputs = False
    db.commit()
    rid = client.post("/v1/moderate/text", json={"text": "secret"}, headers=auth).json()["request_id"]
    row = db.get(RequestRecord, rid)
    assert row.input_text is None and row.input_hash


def test_review_item_for_severe(client, auth, db):
    rid = client.post("/v1/moderate/text", json={"text": "stubhate"}, headers=auth).json()["request_id"]
    item = db.query(ReviewItem).filter_by(request_id=rid).one()
    assert item.reason == "severe" and item.status == "pending"


def test_sample_hit_deterministic():
    assert sample_hit("req_A", 1.0) and not sample_hit("req_A", 0.0)
    assert sample_hit("req_A", 0.5) == sample_hit("req_A", 0.5)
```

Set `review_sample_rate=0.0` in the `settings` fixture so sampling never fires in tests.

- [x] **Step 2: Run → FAIL**

- [x] **Step 3: Implement `services/logging.py`** (`services/__init__.py` empty)

```python
import hashlib

from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext
from moderation_api.db.models import RequestRecord, ReviewItem
from moderation_api.detectors.base import DetectorOutput
from moderation_api.ids import new_id
from moderation_api.schemas.common import Decision


def sample_hit(request_id: str, rate: float) -> bool:
    h = hashlib.sha256(request_id.encode()).hexdigest()[-8:]
    return (int(h, 16) / 0xFFFFFFFF) < rate


def review_reason(decision: Decision, sampled: bool) -> str | None:
    if decision.recommended_action in ("escalate", "remove"):
        return "severe"
    if decision.label != "neutral" and decision.confidence < 0.6:
        return "low_confidence"
    if sampled:
        return "sampled"
    return None


def record_request(
    db: Session,
    *,
    request_id: str,
    key: ApiKeyContext,
    endpoint: str,
    language_requested: str,
    language_detected: str,
    out: DetectorOutput,
    decision: Decision,
    input_text: str,
    context: dict | None,
    latency_ms: int,
    reason: str | None,
) -> None:
    db.add(
        RequestRecord(
            id=request_id,
            api_key_id=key.id,
            endpoint=endpoint,
            model_version=out.model_version,
            language_requested=language_requested,
            language_detected=language_detected,
            label=decision.label,
            scores=decision.scores,
            confidence=decision.confidence,
            target_groups=list(decision.target_groups),
            policy_category=decision.policy_category,
            severity=decision.severity,
            recommended_action=decision.recommended_action,
            needs_review=reason is not None,
            explanation=out.explanation.model_dump(),
            input_hash=hashlib.sha256(input_text.encode()).hexdigest(),
            input_text=input_text if key.store_inputs else None,
            context=context,
            latency_ms=latency_ms,
        )
    )
    if reason is not None:
        db.add(ReviewItem(id=new_id("rev"), request_id=request_id, reason=reason))
    db.commit()
```

- [x] **Step 4: Final handler in `routers/moderate.py`** (replace the whole function)

```python
@router.post("/moderate/text", response_model=TextModerationResponse)
def moderate_text(
    body: TextModerationRequest,
    request: Request,
    key: ApiKeyContext = Depends(rate_limit),
    db: Session = Depends(get_db),
) -> TextModerationResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry
    t0 = perf_counter()
    request_id = request.state.request_id

    if len(body.text) > settings.max_text_chars:
        raise ApiError(413, "payload_too_large", f"text exceeds {settings.max_text_chars} characters")
    if body.language not in LANGUAGES:
        raise ApiError(422, "unsupported_language", "language must be one of auto, en, ur, ur-Latn")

    lang = body.language if body.language != "auto" else detect_language(body.text)
    normalized = normalize(body.text)
    out = registry.run(
        "text",
        DetectorInput(text=body.text, normalized_text=normalized, language=lang),
        settings.detector_timeout_s,
    )
    sampled = sample_hit(request_id, settings.review_sample_rate)
    pol = decide(out.label, out.scores, out.target_groups, normalized, sample_hit=sampled)
    decision = Decision(
        label=out.label,
        scores=out.scores,
        confidence=out.scores[out.label],
        target_groups=out.target_groups,
        **pol.model_dump(),
    )
    latency_ms = int((perf_counter() - t0) * 1000)
    record_request(
        db,
        request_id=request_id,
        key=key,
        endpoint="text",
        language_requested=body.language,
        language_detected=lang,
        out=out,
        decision=decision,
        input_text=body.text,
        context=body.context,
        latency_ms=latency_ms,
        reason=review_reason(decision, sampled),
    )
    return TextModerationResponse(
        request_id=request_id,
        model_version=out.model_version,
        language_detected=lang,
        decision=decision,
        explanation=ExplanationOut(**out.explanation.model_dump()),
        latency_ms=latency_ms,
        created_at=_now_iso(),
    )
```

- [x] **Step 5: Run → pass; commit**

```bash
pytest && ruff format . && ruff check .
git add -A && git commit -m "feat(api): persist requests, create review items, deterministic sampling"
```

---

### Task 12: `POST /v1/feedback` and `GET /v1/usage`

**Files:**
- Create: `moderation_api/schemas/feedback.py`, `moderation_api/schemas/usage.py`, `moderation_api/routers/feedback.py`, `moderation_api/routers/usage.py`
- Modify: `moderation_api/main.py`
- Test: `tests/test_feedback.py`, `tests/test_usage.py`

**Interfaces:**
- Produces: `FeedbackRequest(request_id, correct_label: Label, correct_target_groups=None, note≤500=None)` → `202 {feedback_id, status: "received"}`, creating `ReviewItem(reason="feedback")` when none exists; `GET /v1/usage?from&to` → `{key_prefix, from, to, days: [{date, requests, by_endpoint, by_label}], total}`.

- [x] **Step 1: Failing tests**

`tests/test_feedback.py`:
```python
def test_feedback_accepted(client, auth, db):
    rid = client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).json()["request_id"]
    r = client.post("/v1/feedback", json={"request_id": rid, "correct_label": "offensive",
                                           "note": "sarcasm"}, headers=auth)
    assert r.status_code == 202 and r.json()["feedback_id"].startswith("fb_")
    from moderation_api.db.models import Feedback, ReviewItem

    assert db.query(Feedback).one().correct_label == "offensive"
    assert db.query(ReviewItem).filter_by(request_id=rid).one().reason == "feedback"


def test_feedback_unknown_request_404(client, auth):
    r = client.post("/v1/feedback", json={"request_id": "req_nope", "correct_label": "hate"},
                    headers=auth)
    assert r.status_code == 404 and r.json()["type"].endswith("/not_found")


def test_feedback_bad_label_400(client, auth):
    r = client.post("/v1/feedback", json={"request_id": "req_x", "correct_label": "spam"},
                    headers=auth)
    assert r.status_code == 400
```

`tests/test_usage.py`:
```python
def test_usage_counts(client, auth):
    for t in ["hi", "stubhate", "stuboffend"]:
        client.post("/v1/moderate/text", json={"text": t}, headers=auth)
    r = client.get("/v1/usage", headers=auth)
    assert r.status_code == 200
    b = r.json()
    assert b["total"] == 3 and b["key_prefix"].startswith("mk_test_")
    assert "from" in b and "to" in b
    day = b["days"][0]
    assert day["by_endpoint"]["text"] == 3
    assert day["by_label"] == {"hate": 1, "offensive": 1, "harassment": 0, "neutral": 1}


def test_usage_requires_key(client):
    assert client.get("/v1/usage").status_code == 401
```

- [x] **Step 2: Run → FAIL**

- [x] **Step 3: Implement schemas**

`schemas/feedback.py`:
```python
from pydantic import BaseModel, Field

from moderation_api.detectors.base import Label, TargetGroup


class FeedbackRequest(BaseModel):
    request_id: str
    correct_label: Label
    correct_target_groups: list[TargetGroup] | None = None
    note: str | None = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    feedback_id: str
    status: str = "received"
```

`schemas/usage.py`:
```python
from pydantic import BaseModel, ConfigDict, Field


class UsageDay(BaseModel):
    date: str
    requests: int
    by_endpoint: dict[str, int]
    by_label: dict[str, int]


class UsageResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    key_prefix: str
    from_: str = Field(alias="from")
    to: str
    days: list[UsageDay]
    total: int
```

- [x] **Step 4: Implement routers**

`routers/feedback.py`:
```python
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.db.models import Feedback, RequestRecord, ReviewItem
from moderation_api.db.session import get_db
from moderation_api.errors import ApiError
from moderation_api.ids import new_id
from moderation_api.schemas.feedback import FeedbackRequest, FeedbackResponse

router = APIRouter(prefix="/v1")


@router.post("/feedback", response_model=FeedbackResponse, status_code=202)
def feedback(
    body: FeedbackRequest,
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> FeedbackResponse:
    row = db.get(RequestRecord, body.request_id)
    if row is None or row.api_key_id != key.id:
        raise ApiError(404, "not_found", "request_id not found for this key")
    fb = Feedback(
        id=new_id("fb"),
        request_id=row.id,
        api_key_id=key.id,
        correct_label=body.correct_label,
        correct_target_groups=body.correct_target_groups,
        note=body.note,
    )
    db.add(fb)
    if db.query(ReviewItem).filter_by(request_id=row.id).one_or_none() is None:
        db.add(ReviewItem(id=new_id("rev"), request_id=row.id, reason="feedback"))
        row.needs_review = True
    db.commit()
    return FeedbackResponse(feedback_id=fb.id)
```

`routers/usage.py`:
```python
from datetime import UTC, date, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from moderation_api.auth import ApiKeyContext, require_api_key
from moderation_api.db.models import RequestRecord
from moderation_api.db.session import get_db
from moderation_api.detectors.base import LABELS
from moderation_api.schemas.usage import UsageDay, UsageResponse

router = APIRouter(prefix="/v1")


@router.get("/usage", response_model=UsageResponse, response_model_by_alias=True)
def usage(
    key: ApiKeyContext = Depends(require_api_key),
    db: Session = Depends(get_db),
    from_: date | None = Query(default=None, alias="from"),
    to: date | None = None,
) -> UsageResponse:
    to = to or datetime.now(UTC).date()
    from_ = from_ or (to - timedelta(days=30))
    day = func.date(RequestRecord.created_at)
    rows = (
        db.query(day, RequestRecord.endpoint, RequestRecord.label, func.count())
        .filter(RequestRecord.api_key_id == key.id)
        .filter(day >= from_.isoformat(), day <= to.isoformat())
        .group_by(day, RequestRecord.endpoint, RequestRecord.label)
        .all()
    )
    days: dict[str, UsageDay] = {}
    for d, endpoint, label, n in rows:
        d = str(d)
        u = days.setdefault(
            d, UsageDay(date=d, requests=0, by_endpoint={}, by_label={lbl: 0 for lbl in LABELS})
        )
        u.requests += n
        u.by_endpoint[endpoint] = u.by_endpoint.get(endpoint, 0) + n
        u.by_label[label] = u.by_label.get(label, 0) + n
    return UsageResponse(
        key_prefix=key.prefix,
        **{"from": from_.isoformat()},
        to=to.isoformat(),
        days=sorted(days.values(), key=lambda x: x.date),
        total=sum(u.requests for u in days.values()),
    )
```

`main.py`: `app.include_router(feedback.router)` and `app.include_router(usage.router)`.

- [x] **Step 5: Run → pass; commit**

```bash
pytest && ruff format . && ruff check .
git add -A && git commit -m "feat(api): feedback endpoint and daily usage"
```

---

### Task 13: Docker, Compose, CORS, CI docker job, README, coverage gate

**Files:**
- Create: `apps/api/Dockerfile`, `infra/docker-compose.yml`, `README.md`
- Modify: `.github/workflows/ci.yml`, `moderation_api/main.py`

- [x] **Step 1: `apps/api/Dockerfile`**

```dockerfile
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN useradd -m appuser
COPY pyproject.toml alembic.ini ./
COPY moderation_api ./moderation_api
RUN pip install .
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["sh", "-c", "alembic upgrade head && uvicorn moderation_api.main:app --host 0.0.0.0 --port 8000"]
```

- [x] **Step 2: `infra/docker-compose.yml`**

```yaml
services:
  db:
    image: postgres:16-alpine
    environment:
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: moderation
    ports: ["5432:5432"]
    volumes: ["pgdata:/var/lib/postgresql/data"]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 5s
      timeout: 3s
      retries: 10
  api:
    build: ../apps/api
    environment:
      DATABASE_URL: postgresql+psycopg://postgres:postgres@db:5432/moderation
      TEXT_DETECTOR: ${TEXT_DETECTOR:-stub}
      TEXT_MODEL_PATH: /artifacts/text
      ENV: dev
    volumes: ["../artifacts:/artifacts:ro"]
    ports: ["8000:8000"]
    depends_on:
      db: { condition: service_healthy }
volumes:
  pgdata:
```

- [x] **Step 3: CORS in `main.py`**

```python
from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )
```

- [ ] **Step 4: Verify locally** <!-- Phase 0 run: verified with uvicorn + SQLite only; compose run pending Docker -->

```bash
docker rm -f modb 2>/dev/null
docker compose -f infra/docker-compose.yml up -d --build
curl -s localhost:8000/health
docker compose -f infra/docker-compose.yml exec api python -m moderation_api.cli create-user --id u_local --email local@example.com
docker compose -f infra/docker-compose.yml exec api python -m moderation_api.cli create-key --user-id u_local --name local --env test
curl -s -X POST localhost:8000/v1/moderate/text -H "Authorization: Bearer <key>" -H "content-type: application/json" -d "{\"text\":\"you stubhate people\"}"
```
Expected: health 200 with `"text":"ok"`; moderation JSON with `"label":"hate"`.

- [x] **Step 5: CI docker job** — append to `.github/workflows/ci.yml`:

```yaml
  docker:
    runs-on: ubuntu-latest
    needs: api
    steps:
      - uses: actions/checkout@v4
      - run: docker compose -f infra/docker-compose.yml up -d --build
      - run: |
          for i in $(seq 1 30); do
            curl -sf localhost:8000/health && exit 0; sleep 2; done; exit 1
      - run: docker compose -f infra/docker-compose.yml logs api
        if: failure()
```

- [x] **Step 6: `README.md` (repo root)**

```markdown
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

## Tests and lint

    make test    # pytest with coverage gate 85 %
    make lint    # ruff

## Docker

    docker compose -f infra/docker-compose.yml up -d --build

## Layout and rules

See `AGENTS.md`. Current phase and exit criteria: `docs/spec/14-roadmap-gates.md`.

## Data and ethics

No datasets or user content are committed. See `docs/spec/13-privacy-security.md`.
```

- [x] **Step 7: Coverage gate and final commit**

```bash
make lint && make test
git add -A && git commit -m "chore: Dockerfile, compose, CORS, CI docker job, README"
```
If coverage < 85 %, add tests for: `/health` degraded path (`require_detectors="image"` → 503), `generate_key("prod")` raising `ValueError`, `registry.load_all()` with `text_detector="onnx"` and a missing path raising. Do not lower the gate.

---

## Phase 0 exit checklist

- [ ] `docker compose up` → `/health` 200 with `text: ok`
- [ ] `/v1/moderate/text` end-to-end with stub; `requests` row written
- [ ] 400/401/413/422/429/503/500 all tested with problem+json shape
- [ ] `make test` ≥ 85 % coverage; CI green on `main` (api + postgres + docker jobs)
- [ ] README quickstart verified by someone other than the author in < 15 min

## Self-review notes

- Spec coverage: text endpoint fields, errors table, auth, rate-limit headers, Phase 0 data-model subset, settings list, CI jobs each map to a task. `/metrics`, image/thread endpoints, review and model endpoints are later phases by design.
- Type consistency: `ApiKeyContext(id, prefix, rate_limit_per_min, store_inputs)` identical in Tasks 9–12; `Decision` defined once (Task 6) and reused; `rate_limit` returns `ApiKeyContext` so the Task 11 handler signature is final; `review_reason` and `decide` share the same thresholds (0.6 confidence, escalate/remove).
- No placeholders: all code steps complete; the only generated file is the Alembic migration produced by the command shown.
