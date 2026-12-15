import json
import re

from tests.test_infra_files import REPO, _yaml

GRAFANA = REPO / "infra" / "grafana"
METRIC = re.compile(r"[a-z_]+_(?:total|bucket|depth|ratio|count|inprogress|seconds)\b")


def _dashboard() -> dict:
    return json.loads((GRAFANA / "moderation.json").read_text(encoding="utf-8"))


def _rules() -> dict:
    groups = _yaml(GRAFANA / "provisioning" / "alerting" / "rules.yml")["groups"]
    return {r["uid"]: r for g in groups for r in g["rules"]}


def _expr(rule) -> str:
    return next(d["model"]["expr"] for d in rule["data"] if d["refId"] == "A")


def _threshold(rule) -> dict:
    c = next(d for d in rule["data"] if d["model"].get("type") == "threshold")
    return c["model"]["conditions"][0]["evaluator"]


def test_dashboard_has_the_spec_panels():
    d = _dashboard()
    assert d["uid"] == "moderation"
    titles = [p["title"] for p in d["panels"]]
    for needle in (
        "Requests per second",
        "p50 / p95 / p99",
        "Error rate",
        "Label distribution",
        "Review queue depth",
        "Shadow agreement",
        "Drift",
    ):
        assert any(needle in t for t in titles), needle
    ids = [p["id"] for p in d["panels"]]
    assert len(ids) == len(set(ids))


def test_alert_rules_match_spec():
    rules = _rules()
    lat = rules["moderation-text-p95"]
    assert lat["for"] == "10m" and _threshold(lat) == {"type": "gt", "params": [0.5]}
    assert 'handler="/v1/moderate/text"' in _expr(lat) and "0.95" in _expr(lat)
    err = rules["moderation-error-rate"]
    assert _threshold(err) == {"type": "gt", "params": [0.02]}
    assert 'status="5xx"' in _expr(err)
    drift = rules["moderation-neutral-drift"]
    assert _threshold(drift) == {"type": "gt", "params": [0.15]}
    for part in ('label="neutral"', "[7d]", "[1h]", "abs("):
        assert part in _expr(drift)
    # Ruling 13a: with no neutral series the 1 h numerator must be 0, not "no data" (= OK).
    assert '(sum(rate(moderation_label_total{label="neutral"}[1h])) or vector(0))' in _expr(drift)
    for r in rules.values():
        assert r["condition"] == "C" and r["noDataState"] == "OK"


def test_datasource_uids_line_up():
    path = GRAFANA / "provisioning" / "datasources" / "datasources.yml"
    ds = {d["uid"]: d for d in _yaml(path)["datasources"]}
    assert ds["prometheus"]["url"] == "http://prometheus:9090"
    used = {p["datasource"]["uid"] for p in _dashboard()["panels"]}
    used |= {
        d["datasourceUid"]
        for r in _rules().values()
        for d in r["data"]
        if d["datasourceUid"] != "__expr__"
    }
    assert used <= set(ds)


def _exposed(text: str) -> set[str]:
    names = set()
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ", 3)
            names.add(name)
            if kind == "histogram":
                names |= {f"{name}_bucket", f"{name}_count", f"{name}_sum"}
    return names


def test_every_queried_metric_is_exposed(client, auth):
    client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)
    exposed = _exposed(client.get("/metrics").text)
    exprs = [t["expr"] for p in _dashboard()["panels"] for t in p["targets"] if "expr" in t]
    exprs += [_expr(r) for r in _rules().values()]
    used = {m for e in exprs for m in METRIC.findall(e)}
    assert used and used <= exposed, used - exposed


def _sample_labels(text: str) -> dict[str, set[str]]:
    labels: dict[str, set[str]] = {}
    for line in text.splitlines():
        m = re.match(r"([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})? ", line)
        if line.startswith("#") or not m:
            continue
        names = set(re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="', m.group(2) or ""))
        labels.setdefault(m.group(1), set()).update(names)
    return labels


def family_labels(family) -> set[str]:
    return set(getattr(family, "_labelnames", ()) or ())


def test_queried_label_names_are_exposed(client, auth):
    from moderation_api import observability as obs

    client.post("/v1/moderate/text", json={"text": "hello"}, headers=auth)
    labels = _sample_labels(client.get("/metrics").text)
    # Labelled counters only print samples once used: take their declared label names.
    for m in (obs.MODERATION_LABELS, obs.DETECTOR_ERRORS, obs.REVIEW_ITEMS_CREATED):
        labels.setdefault(m._name + "_total", set()).update(m._labelnames)
    for family in obs._gauge_families():  # gauges print nothing until a shadow model has data
        labels.setdefault(family.name, set()).update(family_labels(family))
    labels.setdefault("detector_latency_seconds_bucket", set()).update({"detector", "le"})
    exprs = [t["expr"] for p in _dashboard()["panels"] for t in p["targets"] if "expr" in t]
    exprs += [_expr(r) for r in _rules().values()]
    checked = 0
    for e in exprs:
        metrics = set(METRIC.findall(e))
        available = {"le"}.union(*(labels.get(m, set()) for m in metrics))
        for metric, matchers in re.findall(r"([a-z_]+)\{([^}]*)\}", e):
            for name in re.findall(r"([a-z_]+)\s*=~?", matchers):
                assert name in labels.get(metric, set()), (metric, name)
                checked += 1
        for group in re.findall(r"by \(([^)]*)\)", e):
            for name in (n.strip() for n in group.split(",")):
                assert name in available, (name, e)
                checked += 1
    assert checked > 10
