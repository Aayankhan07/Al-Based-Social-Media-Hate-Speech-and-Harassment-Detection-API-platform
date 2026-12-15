"""Prometheus metrics (spec 11).

HTTP metrics (request count, latency histogram by endpoint, in-flight) come from
prometheus-fastapi-instrumentator and live in a registry per app. The moderation counters are
module globals in one process-wide registry. /metrics serves both.
"""

from fastapi import FastAPI, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_fastapi_instrumentator import metrics
from prometheus_fastapi_instrumentator.middleware import PrometheusInstrumentatorMiddleware
from sqlalchemy import event

from moderation_api.db.models import RequestRecord, ReviewItem
from moderation_api.logs import log_fields

# DECISION: counters are created once per process (module globals); the HTTP metrics get a fresh
# registry per app so tests can build many apps without "Duplicated timeseries" errors.
PROCESS_REGISTRY = CollectorRegistry()

# Seconds. Covers the text target (300 ms), the text alert (500 ms), image p95 (2 s) and the
# image timeout (15 s).
LATENCY_BUCKETS = (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, 10.0, 15.0)

MODERATION_LABELS = Counter(
    "moderation_label_total",
    "Moderation decisions logged, by endpoint and label",
    ["endpoint", "label"],
    registry=PROCESS_REGISTRY,
)
DETECTOR_LATENCY = Histogram(
    "detector_latency_seconds",
    "Time spent in a detector call (including HTTP for remote detectors)",
    ["detector"],
    buckets=LATENCY_BUCKETS,
    registry=PROCESS_REGISTRY,
)
DETECTOR_ERRORS = Counter(
    "detector_errors_total",
    "Detector calls that raised or timed out",
    ["detector"],
    registry=PROCESS_REGISTRY,
)
RATE_LIMITED = Counter(
    "rate_limited_total", "Requests rejected with 429 rate_limited", registry=PROCESS_REGISTRY
)
REVIEW_ITEMS_CREATED = Counter(
    "review_items_created_total",
    "Review items created, by reason",
    ["reason"],
    registry=PROCESS_REGISTRY,
)


class _InstrumentatorMiddleware(PrometheusInstrumentatorMiddleware):
    """Same middleware, with the in-progress gauge in our registry.

    prometheus-fastapi-instrumentator 8.1.1 creates that gauge without passing `registry`, so it
    lands in the global default registry: a second create_app() then fails with "Duplicated
    timeseries" and the gauge never reaches our /metrics. We build it ourselves.
    """

    def __init__(self, app, *, gauge_registry: CollectorRegistry, **kwargs):
        super().__init__(app, should_instrument_requests_inprogress=False, **kwargs)
        self.inprogress = Gauge(
            "http_requests_inprogress",
            "Number of HTTP requests in progress.",
            ["method", "handler"],
            multiprocess_mode="livesum",
            registry=gauge_registry,
        )
        self.inprogress_labels = True


def setup_metrics(app: FastAPI) -> CollectorRegistry:
    registry = CollectorRegistry()
    app.add_middleware(
        _InstrumentatorMiddleware,
        gauge_registry=registry,
        should_group_status_codes=True,
        should_ignore_untemplated=True,
        excluded_handlers=["/metrics", "/health"],
        instrumentations=[metrics.default(latency_lowr_buckets=LATENCY_BUCKETS, registry=registry)],
        registry=registry,
    )
    app.state.metrics_registry = registry

    @app.get("/metrics", include_in_schema=False)
    def metrics_endpoint() -> Response:
        body = generate_latest(registry) + generate_latest(PROCESS_REGISTRY)
        return Response(body, media_type=CONTENT_TYPE_LATEST)

    return registry


# DECISION: count at insert time so every endpoint (text, image, thread) and every review path
# (policy, sampling, feedback) is covered without router edits. A rolled-back insert can
# over-count by one, which is fine for monitoring.
@event.listens_for(RequestRecord, "after_insert")
def _count_request(mapper, connection, target) -> None:
    MODERATION_LABELS.labels(target.endpoint, target.label).inc()
    log_fields().update(endpoint=target.endpoint, label=target.label)


@event.listens_for(ReviewItem, "after_insert")
def _count_review_item(mapper, connection, target) -> None:
    REVIEW_ITEMS_CREATED.labels(target.reason).inc()
