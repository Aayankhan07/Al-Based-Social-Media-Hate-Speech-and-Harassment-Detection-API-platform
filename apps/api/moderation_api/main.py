import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from moderation_api.auth import KeyCache
from moderation_api.body_limit import BodyLimitMiddleware
from moderation_api.db.session import make_engine, make_session_factory
from moderation_api.detectors.registry import DetectorRegistry
from moderation_api.errors import register_error_handlers
from moderation_api.ids import new_id
from moderation_api.langid import build_langid
from moderation_api.logs import AccessLogMiddleware, configure_logging
from moderation_api.observability import GovernanceCollector, setup_metrics
from moderation_api.ratelimit import (
    IP_LIMITER_MAX_KEYS,
    IpRateLimitMiddleware,
    TokenBucketLimiter,
    build_limiter,
)
from moderation_api.routers import (
    feedback,
    health,
    keys,
    me,
    models,
    moderate,
    requests,
    review,
    usage,
)
from moderation_api.services.governance import version_problems
from moderation_api.settings import Settings, get_settings


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        request.state.request_id = new_id("req")
        response = await call_next(request)
        response.headers["X-Request-Id"] = request.state.request_id
        return response


def _is_remote(registry: DetectorRegistry, name: str) -> bool:
    from moderation_api.detectors.http import HttpDetector

    return isinstance(registry.get(name), HttpDetector)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    app = FastAPI(title="Moderation API", version="1.0.0")
    # Added after the body cap, so it runs first: its 429s still get X-Request-Id, CORS headers, an access-log line
    # and HTTP metrics from the middleware around it.
    # The body cap is innermost of all: the per-address limiter (next) runs first, so an
    # over-limit caller is answered 429 without the body being looked at.
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(IpRateLimitMiddleware)
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.state.settings = settings
    engine = make_engine(settings.database_url, settings.db_pool_size, settings.db_max_overflow)
    app.state.engine = engine
    app.state.session_factory = make_session_factory(engine)
    setup_metrics(app).register(GovernanceCollector(app.state.session_factory))
    registry = DetectorRegistry(settings)
    registry.load_all()
    app.state.registry = registry
    if settings.enforce_active_version:
        with app.state.session_factory() as db:
            loaded = registry.versions()
            # DECISION: a remote detector that was down at start has no version yet ("");
            # it is left out so text keeps serving, as for HttpDetector.load() (spec 04).
            for name in [n for n, v in loaded.items() if not v and _is_remote(registry, n)]:
                logging.getLogger(__name__).warning(
                    "ENFORCE_ACTIVE_VERSION: %s detector version unknown (not reachable at start);"
                    " not checked",
                    name,
                )
                del loaded[name]
            problems = version_problems(db, loaded, registry.shadow_versions())
        if problems:
            raise RuntimeError("ENFORCE_ACTIVE_VERSION: refusing to start: " + "; ".join(problems))
    app.state.limiter = build_limiter(settings, app.state.session_factory)
    app.state.ip_limiter = TokenBucketLimiter(max_keys=IP_LIMITER_MAX_KEYS)
    app.state.key_cache = KeyCache()
    app.state.langid = build_langid(settings)
    app.include_router(health.router)
    app.include_router(moderate.router)
    app.include_router(feedback.router)
    app.include_router(usage.router)
    app.include_router(keys.router)
    app.include_router(me.router)
    app.include_router(review.router)
    app.include_router(models.router)
    app.include_router(requests.router)
    return app


app = create_app()
