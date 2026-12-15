"""End-to-end check of the Phase 6 stack (CI job `ops`; also runs against local compose).

Checks: both API replicas healthy with the image detector reachable over HTTP; an image request
answered by the remote detector; one rate-limit bucket shared by both replicas
(RATE_LIMIT_BACKEND=postgres); /metrics on both; optionally Prometheus scraping both replicas
and Grafana provisioned with the dashboard and the three alert rules. Standard library only.
"""

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

ALERT_UIDS = {"moderation-text-p95", "moderation-error-rate", "moderation-neutral-drift"}


def tiny_png() -> bytes:
    """A valid 1x1 red PNG."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + kind + data + crc

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    pixels = zlib.compress(b"\x00\xff\x00\x00")
    body = chunk(b"IHDR", ihdr) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + body


def call(method, url, body=None, headers=None, timeout=20) -> tuple[int, bytes]:
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"content-type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return 0, str(e).encode()


def wait_for(check, timeout_s: float = 120, every_s: float = 3) -> list[str]:
    deadline = time.monotonic() + timeout_s
    while True:
        problems = check()
        if not problems or time.monotonic() >= deadline:
            return problems
        time.sleep(every_s)


def shared_limit_problems(results: list[tuple[str, int]], limit: int) -> list[str]:
    problems = []
    odd = sorted({s for _, s in results if s not in (200, 429)})
    if odd:
        problems.append(f"unexpected statuses {odd}")
    ok = sum(1 for _, s in results if s == 200)
    # One token can refill during the run (one every 60/limit seconds).
    if not limit <= ok <= limit + 1:
        problems.append(
            f"{ok} requests allowed for a {limit}/min key across replicas, expected {limit}: "
            "limiter not shared?"
        )
    replicas = {r for r, _ in results}
    blocked = {r for r, s in results if s == 429}
    if blocked != replicas:
        problems.append(f"429 seen on {sorted(blocked)} of {sorted(replicas)}")
    return problems


def check_health(apis: list[str]) -> list[str]:
    out = []
    for u in apis:
        s, b = call("GET", f"{u}/health")
        image = json.loads(b or b"{}").get("detectors", {}).get("image") if s == 200 else None
        if image != "ok":
            out.append(f"{u}/health: {s} {b[:200]!r}")
    return out


def check_image(api: str, key: str, expect_version: str) -> list[str]:
    body = {"image_base64": base64.b64encode(tiny_png()).decode(), "caption": "you stubhate"}
    s, b = call("POST", f"{api}/v1/moderate/image", body, {"Authorization": f"Bearer {key}"})
    if s != 200:
        return [f"image request: {s} {b[:300]!r}"]
    version = json.loads(b)["model_version"]
    if not version.startswith("image-") or (expect_version and version != expect_version):
        return [f"image model_version {version!r}"]
    return []


def check_shared_limit(apis: list[str], key: str, limit: int) -> list[str]:
    results = []
    for i in range(2 * limit):
        api = apis[i % len(apis)]
        auth = {"Authorization": f"Bearer {key}"}
        s, _ = call("POST", f"{api}/v1/moderate/text", {"text": "hello"}, auth)
        results.append((api, s))
    return shared_limit_problems(results, limit)


def check_metrics(apis: list[str]) -> list[str]:
    out = []
    for u in apis:
        s, b = call("GET", f"{u}/metrics")
        if s != 200 or b"moderation_label_total" not in b:
            out.append(f"{u}/metrics: {s}")
    return out


def check_prometheus(url: str) -> list[str]:
    s, b = call("GET", f"{url}/api/v1/targets")
    if s != 200:
        return [f"prometheus targets: {s}"]
    targets = [t for t in json.loads(b)["data"]["activeTargets"] if t["labels"].get("job") == "api"]
    down = [t["scrapeUrl"] for t in targets if t["health"] != "up"]
    if len(targets) < 2 or down:
        return [f"prometheus api targets: {len(targets)} found, down {down}"]
    return []


def check_grafana(url: str, auth: str) -> list[str]:
    h = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode()}
    out = []
    s, _ = call("GET", f"{url}/api/dashboards/uid/moderation", headers=h)
    if s != 200:
        out.append(f"grafana dashboard: {s}")
    s, b = call("GET", f"{url}/api/v1/provisioning/alert-rules", headers=h)
    uids = {r["uid"] for r in json.loads(b)} if s == 200 else set()
    if not ALERT_UIDS <= uids:
        out.append(f"grafana alert rules: {s} {sorted(uids)}")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api", required=True)
    p.add_argument("--api-b", required=True)
    p.add_argument("--limit-key", required=True, help="API key with a small rate limit")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--image-key", required=True)
    p.add_argument("--expect-image-version", default="")
    p.add_argument("--prometheus", default="")
    p.add_argument("--grafana", default="")
    p.add_argument("--grafana-auth", default="admin:admin")
    a = p.parse_args(argv)
    apis = [a.api.rstrip("/"), a.api_b.rstrip("/")]
    problems = wait_for(lambda: check_health(apis))
    if not problems:
        problems += check_image(apis[0], a.image_key, a.expect_image_version)
        problems += check_shared_limit(apis, a.limit_key, a.limit)
        problems += check_metrics(apis)
    if a.prometheus:
        problems += wait_for(lambda: check_prometheus(a.prometheus.rstrip("/")))
    if a.grafana:
        problems += wait_for(lambda: check_grafana(a.grafana.rstrip("/"), a.grafana_auth))
    for line in problems:
        print("FAIL", line)
    print("ops smoke:", "FAILED" if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
