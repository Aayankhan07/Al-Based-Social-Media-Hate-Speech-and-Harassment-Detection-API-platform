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
