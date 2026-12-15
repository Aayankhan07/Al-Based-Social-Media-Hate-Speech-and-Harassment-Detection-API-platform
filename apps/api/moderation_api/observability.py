"""Prometheus metrics (spec 11).

HTTP metrics (request count, latency histogram by endpoint, in-flight) come from
prometheus-fastapi-instrumentator and live in a registry per app. The moderation counters are
module globals in one process-wide registry. /metrics serves both.
"""

import logging
import threading
import time

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector
from prometheus_fastapi_instrumentator import metrics
from prometheus_fastapi_instrumentator.middleware import PrometheusInstrumentatorMiddleware
from sqlalchemy import event, func

from moderation_api.db.models import ModelVersion, RequestRecord, ReviewItem
from moderation_api.logs import log_fields

log = logging.getLogger(__name__)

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

    # DECISION: the endpoint closes over nothing. FastAPI keeps endpoint callables in a
    # module-level cache, so a closure over the registry would keep every app's engine alive.
    app.add_api_route("/metrics", _metrics_endpoint, methods=["GET"], include_in_schema=False)
    return registry


def _metrics_endpoint(request: Request) -> Response:
    body = generate_latest(request.app.state.metrics_registry) + generate_latest(PROCESS_REGISTRY)
    return Response(body, media_type=CONTENT_TYPE_LATEST)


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


def _gauge_families(depth=None, shadows=()):
    queue = GaugeMetricFamily("review_queue_depth", "Review items waiting for a first decision")
    if depth is not None:
        queue.add_metric([], depth)
    agree = GaugeMetricFamily(
        "shadow_agreement_ratio",
        "Share of shadow predictions agreeing with the live label",
        labels=["model_version"],
    )
    count = GaugeMetricFamily(
        "shadow_predictions_count", "Shadow predictions stored", labels=["model_version"]
    )
    for version, n, agreement in shadows:
        count.add_metric([version], n)
        if agreement is not None:
            agree.add_metric([version], agreement)
    return [queue, agree, count]


class GovernanceCollector(Collector):
    """Scrape-time gauges read from the database, cached so scrapes stay cheap.

    /metrics is public, so scrapes must not multiply database work: one thread refreshes at a
    time while the others return the cached values (empty gauges before the first success).
    """

    def __init__(self, session_factory, ttl_s: float = 30.0, clock=time.monotonic) -> None:
        self._sf, self._ttl, self._clock = session_factory, ttl_s, clock
        self._cache: tuple[int, list] | None = None
        self._at: float | None = None
        self._lock = threading.Lock()

    def describe(self):
        # Lets the registry learn the names without querying the database at start-up.
        return _gauge_families()

    def _read(self) -> tuple[int, list]:
        from moderation_api.services import governance  # Phase 3

        with self._sf() as db:
            # DECISION: queue depth = first decisions waiting (status pending).
            depth = db.query(func.count(ReviewItem.id)).filter(ReviewItem.status == "pending")
            depth = depth.scalar() or 0
            versions = [
                v for (v,) in db.query(ModelVersion.version).filter(ModelVersion.status == "shadow")
            ]
            shadows = [(v, *governance.shadow_agreement(db, v)) for v in versions]
        return depth, shadows

    def _stale(self) -> bool:
        return self._at is None or self._clock() - self._at >= self._ttl

    def collect(self):
        # DECISION: non-blocking lock; a scrape that loses the race serves the cache instead of
        # waiting on a slow database. A failed read still stamps _at, so it waits for the TTL.
        if self._stale() and self._lock.acquire(blocking=False):
            try:
                if self._stale():
                    try:
                        self._cache = self._read()
                    except Exception:
                        log.exception("governance gauges: database read failed")
                    self._at = self._clock()
            finally:
                self._lock.release()
        cache = self._cache
        return _gauge_families() if cache is None else _gauge_families(*cache)
