import logging

from fastapi import FastAPI

from moderation_api.db.models import RequestRecord
from moderation_api.detectors.base import DetectorInput, DetectorOutput, Explanation

log = logging.getLogger(__name__)


def complete_explanation(
    app: FastAPI,
    request_id: str,
    inp: DetectorInput,
    out: DetectorOutput,
    detector: str = "text",
) -> None:
    """Compute a deferred explanation and store it on the request row."""
    try:
        expl = app.state.registry.explain(detector, inp, out)
    except Exception:
        log.exception("explanation failed for %s", request_id)
        expl = Explanation(method="failed", normalized_text=inp.normalized_text)
    with app.state.session_factory() as db:
        row = db.get(RequestRecord, request_id)
        if row is not None:
            row.explanation = expl.model_dump()
            db.commit()
