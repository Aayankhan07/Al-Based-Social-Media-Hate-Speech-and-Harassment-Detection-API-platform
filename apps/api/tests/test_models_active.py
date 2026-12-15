import json
from datetime import UTC, datetime, timedelta

from moderation_api.db.models import ModelVersion
from moderation_api.routers.models import latest_per_detector, public_metrics

SECRET = "SECRET-TEXT"
BLOCK = {"p": 0.5, "r": 0.5, "f1": 0.5}
# Shape written by ml/moderation_ml/eval/{evaluate,adversarial,bias,probes,benchmark_external}.py
METRICS = {
    "version": "text-a",
    "overall": {"macro_f1": 0.8, "accuracy": 0.9, "per_class": {"hate": BLOCK}, "n": 10},
    "per_language": {"en": {"macro_f1": 0.8, "n": 5}},
    "per_dataset": {"jigsaw": {"macro_f1": 0.7, "n": 5}},
    "confusion": [[1, 0], [0, 1]],
    "latency_cpu_ms": {"p50": 20.0, "p95": 40.0},
    "quantized": True,
    "fp32_macro_f1": 0.79,
    "robustness": {
        "n_items": 500,
        "suite_sha256": "b2",
        "attacks": {"leet": {"n": 3, "drop_points": 1.0, "examples": [SECRET]}},
        "mean_drop_points": 0.8,
        "passed": True,
    },
    "probes": {"n": 1, "correct": 1, "items": [{"text": SECRET, "expected": "hate"}]},
    "data_hash": "abc",
    "bias": {
        "templates": {
            "n": 400,
            "fpr_overall": 0.01,
            "per_group": {"religion": {"n": 3, "fpr": 0.1}},
            "per_term": {"term": {"n": 1, "fpr": 0.0}},
            "passed": True,
            "items": [SECRET],
        },
        "jigsaw_bias": {"n": 9, "overall_auc": 0.9, "identities": {"x": {"n": 1}}},
        "scratch": 1,
    },
    "benchmark": {
        "items_sha256": "i1",
        "suite_sha256": "s1",
        "systems": {
            "ours": {
                "identity_fpr": 0.01,
                "command": ["python", "C:/Users/someone/run.py", SECRET],
                "hardware": "laptop CPU",
                "manifests": {"jigsaw": {"sha256": "m", "n": 1}},
                "latency_ms": {"median": 5.0, "n": 3},
                "path": "C:\\Users\\someone\\data",
            }
        },
        "caveat": "c",
    },
}


def _add(db, version, detector, status, metrics=METRICS, activated=None):
    db.add(
        ModelVersion(
            id=f"mv_{version}",
            detector=detector,
            version=version,
            artifact_uri=f"hf://example/{version}",
            metrics=metrics,
            training_data_hash="internal",
            status=status,
            activated_at=activated or (datetime.now(UTC) if status == "active" else None),
        )
    )
    db.commit()


def test_active_models_are_public_and_whitelisted(client, db):
    _add(db, "text-a", "text", "active")
    _add(db, "text-b", "text", "candidate")
    _add(db, "image-a", "image", "active", {"overall": {"macro_f1": 0.7}})
    r = client.get("/v1/models/active")  # no key, no console session
    assert r.status_code == 200
    assert r.headers["cache-control"] == "public, max-age=60"
    models = r.json()["models"]
    assert [(m["detector"], m["model_version"]) for m in models] == [
        ("image", "image-a"),
        ("text", "text-a"),
    ]
    text = models[1]
    assert text["activated_at"].endswith("Z")
    m = text["metrics"]
    assert m["per_language"]["en"]["macro_f1"] == 0.8
    assert m["bias"]["templates"]["fpr_overall"] == 0.01
    assert m["bias"]["jigsaw_bias"]["overall_auc"] == 0.9
    assert "scratch" not in m["bias"]
    assert m["benchmark"]["systems"]["ours"]["identity_fpr"] == 0.01
    assert m["benchmark"]["items_sha256"] == "i1"
    assert m["benchmark"]["systems"]["ours"]["hardware"] == "laptop CPU"
    assert m["robustness"]["suite_sha256"] == "b2"
    assert "probes" not in m and "data_hash" not in m and "fp32_macro_f1" not in m
    assert "artifact_uri" not in text and "training_data_hash" not in text


def test_nothing_text_or_local_leaks(client, db):
    _add(db, "text-a", "text", "active")
    body = client.get("/v1/models/active").text
    for needle in (SECRET, "someone", "C:", "command", "manifests", '"items"'):
        assert needle not in body, needle
    assert '"examples"' not in body


def test_non_dict_metrics_give_empty():
    assert public_metrics("x") == {}
    assert public_metrics(None) == {}
    assert public_metrics([1]) == {}


def test_bias_that_is_not_a_dict_is_dropped():
    assert "bias" not in public_metrics({"bias": "text", "overall": {}})
    assert public_metrics({"bias": ["x"]}) == {}


def test_one_entry_per_detector_latest_activation_wins():
    # The database allows one active row per detector, so this is checked on unsaved rows.
    now = datetime.now(UTC)

    def mv(v, at):
        return ModelVersion(detector="text", version=v, status="active", activated_at=at)

    rows = [mv("nul", None), mv("old", now - timedelta(days=2)), mv("new", now)]
    assert latest_per_detector(rows)["text"].version == "new"
    assert latest_per_detector(rows[:1] + rows[1:2])["text"].version == "old"
    assert latest_per_detector(rows[:1])["text"].version == "nul"


def test_no_active_models(client):
    assert client.get("/v1/models/active").json() == {"models": []}


def test_admin_listing_still_needs_a_console_session(client):
    assert client.get("/v1/models").status_code == 401
    assert json.dumps(client.get("/v1/models/active").json())
