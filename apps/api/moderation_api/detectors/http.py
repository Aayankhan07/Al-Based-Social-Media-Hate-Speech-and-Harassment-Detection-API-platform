"""A detector that runs in another process (spec 07 Serving; compose service image-detector).

Thread-safe: httpx.Client is, and the small mutable state (version, health) is guarded by a lock.
Error messages are sent to API clients, so they never contain the remote URL or the token.
"""

import logging
import threading
import time

import httpx
from pydantic import ValidationError

from moderation_api.detectors.base import DetectorInput, DetectorOutput, Explanation
from moderation_api.detectors.image_utils import InvalidImage
from moderation_api.detectors.registry import DetectorRegistry, DetectorUnavailable
from moderation_api.detectors.wire import encode_input

log = logging.getLogger(__name__)
HEALTH_TTL_S = 10.0
HEALTH_CHECK_TIMEOUT_S = 2.0


def _make_client(base_url: str, timeout_s: float) -> httpx.Client:
    return httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)


class HttpDetector:
    def __init__(
        self, name: str, base_url: str, *, timeout_s: float, token: str = "", clock=time.monotonic
    ) -> None:
        self.name = name
        self.version = ""
        self._url = base_url  # may be logged, never put in an error message
        self._client = _make_client(base_url, timeout_s)
        self._token = token
        self._clock = clock
        self._lock = threading.Lock()
        self._checking = False
        self._healthy = False
        self._checked_at: float | None = None

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._token}"} if self._token else {}

    def load(self) -> None:
        # DECISION: start even when the remote is down, so text keeps working; /health shows
        # "error" and image requests get 503 until it answers.
        if not self._check():
            log.warning("%s detector at %s is not reachable yet", self.name, self._url)

    def _probe(self) -> tuple[bool, str | None]:
        try:
            r = self._client.get("/health", timeout=HEALTH_CHECK_TIMEOUT_S)
            if r.status_code != 200:
                return False, None
            version = r.json()["version"]
            return (True, version) if isinstance(version, str) else (False, None)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return False, None
        except Exception:
            # e.g. RuntimeError from a closed client: unhealthy, never a stuck single-flight flag.
            log.exception("%s detector health probe crashed", self.name)
            return False, None

    def _check(self) -> bool:
        healthy, version = False, None
        try:
            healthy, version = self._probe()
        finally:
            with self._lock:
                self._healthy = healthy
                if version:
                    self.version = version
                self._checked_at = self._clock()
                self._checking = False
        return healthy

    def health(self) -> bool:
        with self._lock:
            fresh = self._checked_at is not None and self._clock() - self._checked_at < HEALTH_TTL_S
            # Single flight: while one caller probes a slow or down remote, the others take the
            # last known answer instead of each paying the probe.
            if fresh or self._checking:
                return self._healthy
            self._checking = True
        return self._check()

    def _post(self, path: str, body: dict) -> dict:
        try:
            r = self._client.post(path, json=body, headers=self._headers())
        except httpx.HTTPError as e:
            raise DetectorUnavailable(
                f"{self.name} detector unreachable ({type(e).__name__})"
            ) from e
        if r.status_code == 415:
            raise InvalidImage("remote detector could not decode the image")
        if r.status_code != 200:
            raise DetectorUnavailable(f"{self.name} detector returned {r.status_code}")
        try:
            return r.json()
        except ValueError as e:
            raise DetectorUnavailable(f"{self.name} detector returned an invalid answer") from e

    def _validated(self, model, path: str, body: dict):
        data = self._post(path, body)
        try:
            return model.model_validate(data)
        except ValidationError as e:
            raise DetectorUnavailable(f"{self.name} detector returned an invalid answer") from e

    def predict(self, inp: DetectorInput) -> DetectorOutput:
        out = self._validated(DetectorOutput, "/v1/predict", encode_input(inp))
        try:
            DetectorRegistry.validate_output(out)
            if not out.model_version:
                raise ValueError("model_version is empty")
        except ValueError as e:
            raise DetectorUnavailable(f"{self.name} detector returned an invalid answer") from e
        with self._lock:
            self.version = out.model_version
        return out

    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]:
        return [self.predict(i) for i in inps]

    def explain(self, inp: DetectorInput, out: DetectorOutput) -> Explanation:
        body = {"input": encode_input(inp), "output": out.model_dump()}
        return self._validated(Explanation, "/v1/explain", body)
