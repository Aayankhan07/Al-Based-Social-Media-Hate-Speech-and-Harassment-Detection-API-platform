import pytest
from fastapi.testclient import TestClient

from moderation_api.detector_server import create_detector_app
from moderation_api.detectors.base import (
    DetectorInput,
    DetectorOutput,
    Explanation,
    Region,
    Span,
)
from moderation_api.detectors.image_utils import InvalidImage
from moderation_api.detectors.wire import WireInput, decode_input, encode_input

H = {"Authorization": "Bearer s3cret"}
IMG = b"\x89PNG\r\n\x1a\nstubhate"


@pytest.fixture
def server(settings):
    settings.image_detector = "stub"
    settings.detector_shared_token = "s3cret"
    return TestClient(create_detector_app(settings))


def test_wire_roundtrip():
    inp = DetectorInput(image=IMG, caption="c", language="en", text="t", normalized_text="t")
    assert decode_input(WireInput(**encode_input(inp))) == inp


def test_health(server):
    r = server.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "detector": "image",
        "version": "image-stub-0.0.1",
        "device": "cpu",
    }


def test_predict(server):
    body = encode_input(DetectorInput(image=IMG, caption="x stubhate"))
    r = server.post("/v1/predict", json=body, headers=H)
    assert r.status_code == 200, r.text
    out = DetectorOutput.model_validate(r.json())
    assert out.label == "hate" and out.model_version == "image-stub-0.0.1"


def test_token_required(server):
    body = encode_input(DetectorInput(image=IMG))
    assert server.post("/v1/predict", json=body).status_code == 401
    wrong = {"Authorization": "Bearer no"}
    assert server.post("/v1/predict", json=body, headers=wrong).status_code == 401


def test_non_ascii_token_is_401(server):
    body = encode_input(DetectorInput(image=IMG))
    r = server.post(
        "/v1/predict", json=body, headers={"Authorization": "Bearer s\u00e9cret".encode("latin-1")}
    )
    assert r.status_code == 401


def test_invalid_image_is_415(server):
    def bad(inp):
        raise InvalidImage("not an image")

    server.app.state.registry.get("image").predict = bad
    r = server.post("/v1/predict", json=encode_input(DetectorInput(image=b"x")), headers=H)
    assert r.status_code == 415 and r.json()["error"] == "invalid_image"


def test_malformed_base64_is_415(server):
    r = server.post("/v1/predict", json={"image_base64": "!!not base64!!"}, headers=H)
    assert r.status_code == 415 and r.json()["error"] == "invalid_image"


def test_errors_do_not_echo_request_content(server):
    secret = "SECRET-CAPTION-CONTENT"
    r = server.post(
        "/v1/predict", json={"caption": 12345, "text": secret, "image_base64": secret}, headers=H
    )
    assert secret not in r.text
    r = server.post("/v1/predict", json={"caption": ["SECRET-CAPTION-CONTENT"]}, headers=H)
    assert r.status_code == 422 and secret not in r.text

    def bad(inp):
        raise InvalidImage(f"cannot decode {inp.caption}")

    server.app.state.registry.get("image").predict = bad
    r = server.post("/v1/predict", json={"caption": secret, "image_base64": "eA=="}, headers=H)
    assert r.status_code == 415 and secret not in r.text


def test_explain(server):
    inp = encode_input(DetectorInput(image=IMG, caption="x stubhate"))
    out = server.post("/v1/predict", json=inp, headers=H).json()
    r = server.post("/v1/explain", json={"input": inp, "output": out}, headers=H)
    assert r.status_code == 200 and r.json()["method"] == "stub"


def test_extra_and_regions_survive_the_round_trip(server):
    """Everything the API reads from an image detector's output must cross the wire."""
    full = DetectorOutput(
        label="hate",
        scores={"hate": 0.9, "offensive": 0.0, "harassment": 0.0, "neutral": 0.1},
        target_groups=["religion"],
        explanation=Explanation(
            method="occlusion+gradcam",
            spans=[Span(start=0, end=3, text="abc", weight=0.5)],
            regions=[Region(x=0.1, y=0.2, w=0.3, h=0.4, weight=0.7)],
            normalized_text="abc",
        ),
        model_version="image-stub-0.0.1",
        language="ur",
        extra={
            "ocr_text": "\u0627\u0628 abc",
            "text": "abc",
            "ocr_words": [{"text": "abc", "x": 1.0, "y": 2.0, "w": 3.0, "h": 4.0, "conf": 0.9}],
            "offsets": [(0, 3)],
        },
    )

    def fixed(inp):
        return full

    server.app.state.registry.get("image").predict = fixed
    r = server.post("/v1/predict", json=encode_input(DetectorInput(image=IMG)), headers=H)
    assert r.status_code == 200
    got = DetectorOutput.model_validate(r.json())
    assert got.extra["ocr_text"] == full.extra["ocr_text"]
    assert got.extra["ocr_words"] == full.extra["ocr_words"]
    assert [tuple(o) for o in got.extra["offsets"]] == [(0, 3)]
    assert got.explanation == full.explanation
    assert got.language == "ur" and got.target_groups == ["religion"]
    assert got.scores == full.scores


def test_without_image_detector_health_is_503(settings):
    settings.image_detector = "none"
    r = TestClient(create_detector_app(settings)).get("/health")
    assert r.status_code == 503 and r.json()["status"] == "missing"


def test_never_proxies_to_itself(settings):
    settings.image_detector = "stub"
    settings.image_detector_url = "http://elsewhere:8001"
    srv = create_detector_app(settings)
    assert type(srv.state.registry.get("image")).__name__ == "StubImageDetector"


async def _asgi(app, headers, chunks, path="/v1/predict"):
    """Drive the ASGI app directly; returns (status, number of body messages read)."""
    sent: list[dict] = []
    reads = 0
    queue = list(chunks)

    async def receive():
        nonlocal reads
        reads += 1
        if queue:
            body = queue.pop(0)
            return {"type": "http.request", "body": body, "more_body": bool(queue)}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
        "http_version": "1.1",
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 1),
    }
    await app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    return start["status"], reads


def _cap(server) -> int:
    from moderation_api.detector_server import max_body_bytes

    return max_body_bytes(server.app.state.settings)


def test_cap_covers_base64_of_a_max_image_plus_allowance(server):
    s = server.app.state.settings
    assert _cap(server) >= (s.max_image_bytes * 4 + 2) // 3 + 1024 * 1024


def test_no_token_with_huge_length_is_401_without_reading_the_body(server):
    import asyncio

    status, reads = asyncio.run(_asgi(server.app, [("content-length", str(10**10))], [b"x"]))
    assert status == 401 and reads == 0


def test_wrong_scheme_is_401(server):
    r = server.post(
        "/v1/predict",
        json=encode_input(DetectorInput(image=IMG)),
        headers={"Authorization": "s3cret"},
    )
    assert r.status_code == 401


def test_declared_oversize_is_413_without_reading_the_body(server):
    import asyncio

    status, reads = asyncio.run(
        _asgi(
            server.app,
            [("authorization", "Bearer s3cret"), ("content-length", str(_cap(server) + 1))],
            [b"x"],
        )
    )
    assert status == 413 and reads == 0


def test_streamed_oversize_is_413(server):
    import asyncio

    cap = _cap(server)
    chunk = b"x" * (cap // 4 + 1)
    status, reads = asyncio.run(
        _asgi(server.app, [("authorization", "Bearer s3cret")], [chunk] * 6)
    )
    assert status == 413 and reads <= 6


def test_max_size_image_still_passes(server):
    image = b"\x89PNG\r\n\x1a\nstubhate" + b"\0" * (server.app.state.settings.max_image_bytes - 16)
    r = server.post("/v1/predict", json=encode_input(DetectorInput(image=image)), headers=H)
    assert r.status_code == 200, r.text[:200]


def test_health_needs_no_token_and_unknown_paths_need_one(server):
    assert server.get("/health").status_code == 200
    assert server.get("/nope").status_code == 401
