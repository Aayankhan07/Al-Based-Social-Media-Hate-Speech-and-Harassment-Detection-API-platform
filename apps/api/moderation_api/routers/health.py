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
    body = {
        "status": "ok" if ok else "degraded",
        "detectors": statuses,
        "version": settings.git_sha,
    }
    return JSONResponse(body, status_code=200 if ok else 503)
