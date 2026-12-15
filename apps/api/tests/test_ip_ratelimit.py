import io
import json
from types import SimpleNamespace

import pytest
from starlette.datastructures import Headers

from moderation_api.logs import configure_logging
from moderation_api.observability import PROCESS_REGISTRY
from moderation_api.ratelimit import TokenBucketLimiter, client_address, normalize_address
from moderation_api.settings import Settings


def _req(peer="203.0.113.9", xff=()):
    raw = [(b"x-forwarded-for", v.encode()) for v in xff]
    return SimpleNamespace(client=SimpleNamespace(host=peer), headers=Headers(raw=raw))


def _keys(app):
    return set(app.state.ip_limiter._state)


def _hit(client, xff=None, **kw):
    headers = {"X-Forwarded-For": xff} if xff else {}
    headers.update(kw.pop("headers", {}))
    return client.get("/v1/usage", headers=headers, **kw)


def test_defaults():
    s = Settings(_env_file=None)
    assert s.ip_rate_limit_per_min == 200
    assert s.ip_rate_limit_trusted_proxy_hops == 0
    with pytest.raises(ValueError):
        Settings(_env_file=None, ip_rate_limit_trusted_proxy_hops=-1)
    with pytest.raises(ValueError):
        Settings(_env_file=None, ip_rate_limit_per_min=-1)


def test_ip_limit_applies_before_auth(client, settings):
    settings.ip_rate_limit_per_min = 2
    assert [_hit(client).status_code for _ in range(3)] == [401, 401, 429]
    r = _hit(client)
    assert r.headers["content-type"].startswith("application/problem+json")
    assert r.json()["type"].endswith("/rate_limited")
    assert int(r.headers["retry-after"]) >= 1
    assert r.headers["x-request-id"].startswith("req_")


def test_ip_limit_counts_valid_keys_too(client, settings, auth):
    settings.ip_rate_limit_per_min = 1
    assert client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).status_code == 200
    assert client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth).status_code == 429


def test_operational_endpoints_are_not_limited(client, settings):
    settings.ip_rate_limit_per_min = 1
    assert [client.get("/health").status_code for _ in range(3)] == [200, 200, 200]


def test_zero_disables(client, settings):
    settings.ip_rate_limit_per_min = 0
    assert {_hit(client).status_code for _ in range(5)} == {401}


def test_preflight_is_not_limited(client, settings):
    settings.ip_rate_limit_per_min = 1
    hdrs = {"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"}
    codes = [client.options("/v1/usage", headers=hdrs).status_code for _ in range(3)]
    assert codes == [200, 200, 200]
    assert _keys(client.app) == set()


def test_spoofed_forwarded_for_ignored_with_zero_hops(client, settings):
    settings.ip_rate_limit_per_min = 2
    codes = [_hit(client, xff=f"198.51.100.{i}").status_code for i in range(3)]
    assert codes == [401, 401, 429]
    assert _keys(client.app) == {"ip:testclient"}


def test_right_most_nth_entry_with_one_hop(client, settings):
    settings.ip_rate_limit_per_min = 1
    settings.ip_rate_limit_trusted_proxy_hops = 1
    # the client prepends a fake entry; the proxy appends the real peer last
    assert _hit(client, xff="9.9.9.9, 198.51.100.7").status_code == 401
    assert _hit(client, xff="8.8.8.8, 198.51.100.7").status_code == 429  # same real client
    assert _hit(client, xff="9.9.9.9, 198.51.100.8").status_code == 401  # another real client
    assert _keys(client.app) == {"ip:198.51.100.7", "ip:198.51.100.8"}


def test_right_most_nth_entry_with_two_hops(client, settings):
    settings.ip_rate_limit_per_min = 1
    settings.ip_rate_limit_trusted_proxy_hops = 2
    assert _hit(client, xff="1.1.1.1, 198.51.100.7, 10.0.0.1").status_code == 401
    assert _hit(client, xff="2.2.2.2, 198.51.100.7, 10.0.0.2").status_code == 429
    assert _keys(client.app) == {"ip:198.51.100.7"}


def test_client_address_selection():
    assert client_address(_req(xff=["1.1.1.1, 2.2.2.2, 3.3.3.3"]), 0) == "203.0.113.9"
    assert client_address(_req(xff=["1.1.1.1, 2.2.2.2, 3.3.3.3"]), 1) == "3.3.3.3"
    assert client_address(_req(xff=["1.1.1.1, 2.2.2.2, 3.3.3.3"]), 3) == "1.1.1.1"
    # fewer entries than hops: fall back to the connection address, never the left-most
    assert client_address(_req(xff=["1.1.1.1"]), 2) == "203.0.113.9"
    assert client_address(_req(), 1) == "203.0.113.9"
    # garbage
    assert client_address(_req(xff=["1.1.1.1, not-an-ip"]), 1) == "203.0.113.9"
    assert client_address(_req(xff=["1.1.1.1, "]), 1) == "203.0.113.9"
    assert client_address(_req(xff=["999.1.1.1"]), 1) == "203.0.113.9"


def test_several_forwarded_for_headers_are_joined():
    req = _req(xff=["1.1.1.1, 2.2.2.2", "3.3.3.3", "4.4.4.4"])
    assert client_address(req, 1) == "4.4.4.4"
    assert client_address(req, 2) == "3.3.3.3"
    assert client_address(req, 3) == "2.2.2.2"


def test_normalisation():
    assert normalize_address("203.0.113.9:5555") == "203.0.113.9"
    assert normalize_address("[2001:db8::1]:443") == "2001:db8::/64"
    assert normalize_address("::ffff:203.0.113.9") == "203.0.113.9"
    assert normalize_address("2001:db8:0:1:aaaa::1") == normalize_address("2001:db8:0:1:bbbb::2")
    assert normalize_address("2001:db8:0:1::1") != normalize_address("2001:db8:0:2::1")
    assert normalize_address("garbage") is None
    assert normalize_address("") is None
    assert normalize_address("[2001:db8::1") is None


def test_ipv6_clients_in_one_64_share_a_bucket(client, settings):
    settings.ip_rate_limit_per_min = 1
    settings.ip_rate_limit_trusted_proxy_hops = 1
    assert _hit(client, xff="2001:db8:0:1:aaaa::1").status_code == 401
    assert _hit(client, xff="2001:db8:0:1:bbbb::2").status_code == 429
    assert _hit(client, xff="2001:db8:0:2::1").status_code == 401


def test_eviction_bound():
    lim = TokenBucketLimiter(max_keys=100)
    for i in range(1000):
        lim.check(f"ip:{i}", 10)
    assert len(lim._state) == 100
    assert "ip:999" in lim._state and "ip:0" not in lim._state
    # a recently used key survives
    lim.check("ip:950", 10)
    for i in range(1000, 1090):
        lim.check(f"ip:{i}", 10)
    assert "ip:950" in lim._state


def test_unbounded_by_default_for_key_limiter():
    lim = TokenBucketLimiter()
    for i in range(300):
        lim.check(f"k{i}", 10)
    assert len(lim._state) == 300


def test_app_limiter_is_bounded(app):
    assert app.state.ip_limiter._max_keys == 10_000


def test_429_has_cors_request_id_log_and_metrics(client, settings):
    settings.ip_rate_limit_per_min = 1
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    try:
        before = PROCESS_REGISTRY.get_sample_value("rate_limited_total")
        origin = {"Origin": "http://localhost:3000"}
        assert _hit(client, headers=origin).status_code == 401
        r = _hit(client, headers=origin, params={"x": "1"})
        assert r.status_code == 429
        assert r.headers["access-control-allow-origin"] == "http://localhost:3000"
        assert r.headers["x-request-id"].startswith("req_")
        assert r.json()["request_id"] == r.headers["x-request-id"]
        # unrouted path: rejected before routing
        assert client.get("/v1/no-such-thing-xyz").status_code == 429
    finally:
        configure_logging("INFO")
    lines = [json.loads(x) for x in buf.getvalue().splitlines() if x.strip()]
    lines = [x for x in lines if x.get("event") == "request" and x["status"] == 429]
    assert len(lines) == 2
    assert lines[0]["request_id"] == r.headers["x-request-id"]
    assert lines[0]["path"] == "/v1/usage"
    assert "testclient" not in buf.getvalue()
    assert "ip:" not in buf.getvalue()
    assert PROCESS_REGISTRY.get_sample_value("rate_limited_total") == before + 2
    text = client.get("/metrics").text
    assert "no-such-thing-xyz" not in text  # no label from a raw path
    assert 'status="4xx"' in text
