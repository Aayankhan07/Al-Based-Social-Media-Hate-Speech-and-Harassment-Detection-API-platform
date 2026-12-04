from fastapi import FastAPI

from moderation_api.detectors.registry import DetectorRegistry
from moderation_api.routers import health, moderate
from moderation_api.settings import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Moderation API", version="1.0.0")
    app.state.settings = settings
    registry = DetectorRegistry(settings)
    registry.load_all()
    app.state.registry = registry
    app.include_router(health.router)
    app.include_router(moderate.router)
    return app


app = create_app()
