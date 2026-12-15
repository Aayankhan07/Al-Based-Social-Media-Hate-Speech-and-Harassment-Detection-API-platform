from datetime import UTC, date, datetime, timedelta

from moderation_api.db.models import UsageDaily
from tests.helpers_ops import ops_request


def test_usage_counts(client, auth):
    for t in ["hi", "stubhate", "stuboffend"]:
        client.post("/v1/moderate/text", json={"text": t}, headers=auth)
    r = client.get("/v1/usage", headers=auth)
    assert r.status_code == 200
    b = r.json()
    assert b["total"] == 3 and b["key_prefix"].startswith("mk_test_")
    assert "from" in b and "to" in b
    day = b["days"][0]
    assert day["by_endpoint"]["text"] == 3
    assert day["by_label"] == {"hate": 1, "offensive": 1, "harassment": 0, "neutral": 1}


def test_usage_requires_key(client):
    assert client.get("/v1/usage").status_code == 401


def _ud(key_id, day, label, count):
    return UsageDaily(api_key_id=key_id, date=day, endpoint="text", label=label, count=count)


def test_usage_reads_materialised_days(client, auth, db):
    today = datetime.now(UTC).date()
    yesterday = today - timedelta(days=1)
    # Only usage_daily knows about yesterday: proves the router reads the table.
    db.add(_ud("key_test", yesterday, "hate", 7))
    db.commit()
    client.post("/v1/moderate/text", json={"text": "hi"}, headers=auth)
    b = client.get("/v1/usage", headers=auth).json()
    days = {d["date"]: d for d in b["days"]}
    assert days[yesterday.isoformat()]["by_label"]["hate"] == 7
    assert days[yesterday.isoformat()]["requests"] == 7
    assert days[today.isoformat()]["requests"] == 1
    assert b["total"] == 8


def test_days_after_watermark_are_computed_live(client, auth, db):
    today = datetime.now(UTC).date()
    old = today - timedelta(days=3)
    db.add(_ud("key_test", old, "neutral", 2))
    two_days_ago = datetime.now(UTC) - timedelta(days=2)
    db.add(ops_request("req_live", label="offensive", created_at=two_days_ago))
    db.commit()
    days = {d["date"]: d for d in client.get("/v1/usage", headers=auth).json()["days"]}
    assert days[old.isoformat()]["requests"] == 2
    assert days[two_days_ago.date().isoformat()]["by_label"]["offensive"] == 1


def test_other_keys_rows_are_not_shown(client, auth, db):
    db.add(_ud("key_other", datetime.now(UTC).date() - timedelta(days=1), "hate", 9))
    db.commit()
    assert client.get("/v1/usage", headers=auth).json()["total"] == 0


def test_from_to_bounds_apply_to_materialised_days(client, auth, db):
    db.add(_ud("key_test", date(2026, 1, 1), "hate", 4))
    db.commit()
    assert client.get("/v1/usage?from=2026-01-02&to=2026-01-05", headers=auth).json()["total"] == 0
    assert client.get("/v1/usage?from=2026-01-01&to=2026-01-01", headers=auth).json()["total"] == 4
