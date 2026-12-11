import logging

from fastapi import FastAPI

from moderation_api.db.models import RequestRecord
from moderation_api.detectors.base import DetectorInput, DetectorOutput, Explanation
from moderation_api.services.retention import redact_explanation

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
        # Only fill a pending explanation: never resurrect text after DELETE or a purge.
        if row is not None and row.explanation.get("method") == "pending":
            data = expl.model_dump()
            row.explanation = data if row.api_key.store_inputs else redact_explanation(data)
            db.commit()
