import logging
from time import perf_counter

from fastapi import FastAPI

from moderation_api.db.models import ShadowPrediction
from moderation_api.detectors.base import DetectorInput
from moderation_api.ids import new_id

log = logging.getLogger(__name__)


def run_shadow(app: FastAPI, request_id: str, name: str, inp: DetectorInput) -> None:
    """Score a live request with the shadow model after the response is sent (spec 09).

    Failures are logged and dropped: the shadow never affects callers.
    """
    det = app.state.registry.shadow(name)
    if det is None:
        return
    t0 = perf_counter()
    try:
        out = det.predict(inp)
    except Exception:
        log.exception("shadow %s failed for %s", name, request_id)
        return
    latency_ms = int((perf_counter() - t0) * 1000)
    with app.state.session_factory() as db:
        db.add(
            ShadowPrediction(
                id=new_id("shd"),
                request_id=request_id,
                model_version=out.model_version,
                label=out.label,
                scores=dict(out.scores),
                latency_ms=latency_ms,
            )
        )
        db.commit()
