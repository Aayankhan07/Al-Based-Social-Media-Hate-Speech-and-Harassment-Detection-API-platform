import json

import pytest
from sqlalchemy import select

from moderation_api.cli import main
from moderation_api.db.models import AuditLog, ModelVersion, User
from tests.helpers_governance import add_version


def test_cli_creates_user_and_key(app, capsys, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["create-user", "--id", "u_cli", "--email", "cli@example.com"])
    main(["create-key", "--user-id", "u_cli", "--name", "dev", "--env", "test"])
    assert "mk_test_" in capsys.readouterr().out


def test_cli_set_role_creates_updates_and_audits(app, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(
        [
            "set-role",
            "--id",
            "u_x",
            "--email",
            "x@example.com",
            "--role",
            "reviewer",
            "--actor",
            "cli:t",
        ]
    )
    main(["set-role", "--id", "u_x", "--role", "admin", "--actor", "cli:t"])
    with app.state.session_factory() as db:
        assert db.get(User, "u_x").role == "admin"
        details = [a.detail for a in db.query(AuditLog).filter_by(subject="u_x")]
    assert sorted(details, key=lambda d: d["to"]) == [
        {"from": "reviewer", "to": "admin"},
        {"from": None, "to": "reviewer"},
    ]


def test_cli_set_role_unknown_user_needs_email(app, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    with pytest.raises(SystemExit):
        main(["set-role", "--id", "u_missing", "--role", "admin"])


def test_cli_purge_inputs(app, capsys, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["purge-inputs", "--days", "30"])
    assert "purged inputs of 0 requests" in capsys.readouterr().out


def test_cli_models_promote_and_report(app, capsys, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    with app.state.session_factory() as db:
        add_version(db, "t1")
    main(["promote", "t1", "active", "--actor", "cli:test"])
    assert "t1: candidate -> active" in capsys.readouterr().out
    main(["models"])
    assert "t1\ttext\tactive" in capsys.readouterr().out
    main(["shadow-report", "t1"])
    assert json.loads(capsys.readouterr().out)["n_predictions"] == 0
    with app.state.session_factory() as db:
        add_version(db, "t2")
    with pytest.raises(SystemExit) as e:
        main(["promote", "t2", "active"])
    assert e.value.code == 1 and "shadow first" in capsys.readouterr().out


def test_cli_create_user_rejects_unknown_role(app, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    with pytest.raises(SystemExit):
        main(["create-user", "--id", "u_bad", "--email", "b@example.com", "--role", "root"])


def test_cli_create_user_does_not_change_existing_role(app, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["create-user", "--id", "u_keep", "--email", "k@example.com", "--role", "admin"])
    with pytest.raises(SystemExit) as e:
        main(["create-user", "--id", "u_keep", "--email", "k@example.com", "--role", "developer"])
    assert "set-role" in str(e.value)
    with app.state.session_factory() as db:
        assert db.get(User, "u_keep").role == "admin"


def test_create_key_with_rate_limit(app, capsys, monkeypatch):
    from moderation_api.db.models import ApiKey

    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["create-user", "--id", "u_rl", "--email", "rl@example.com"])
    main(["create-key", "--user-id", "u_rl", "--name", "load", "--rate-limit", "5"])
    key = capsys.readouterr().out.strip().splitlines()[-1]
    with app.state.session_factory() as db:
        assert db.query(ApiKey).filter(ApiKey.prefix == key[:11]).one().rate_limit_per_min == 5


@pytest.mark.parametrize("value", ["0", "-3"])
def test_create_key_rejects_rate_limit_below_one(value, capsys):
    with pytest.raises(SystemExit):
        main(["create-key", "--user-id", "u", "--name", "n", "--rate-limit", value])
    assert "--rate-limit" in capsys.readouterr().err


def _bench_file(tmp_path, content):
    f = tmp_path / "bench.json"
    f.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return str(f)


def test_attach_benchmark(app, db, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    add_version(db, "text-a", status="active")
    f = _bench_file(tmp_path, {"systems": {"ours": {"version": "text-a", "identity_fpr": 0.01}}})
    main(["attach-metrics", "text-a", f, "--key", "benchmark", "--actor", "u_admin"])
    db.expire_all()
    mv = db.scalar(select(ModelVersion).where(ModelVersion.version == "text-a"))
    assert mv.metrics["benchmark"] == {
        "systems": {"ours": {"version": "text-a", "identity_fpr": 0.01}}
    }
    row = db.scalars(select(AuditLog).where(AuditLog.action == "model.metrics_attached")).one()
    assert row.subject == "text-a" and row.actor_id == "u_admin"
    assert row.detail["key"] == "benchmark" and len(row.detail["sha256"]) == 64
    assert "attached benchmark to text-a" in capsys.readouterr().out


@pytest.mark.parametrize(
    "systems, message",
    [
        ({}, "systems.ours.version"),
        ({"ours": {"identity_fpr": 0.01}}, "systems.ours.version"),
        ({"ours": {"version": 3}}, "systems.ours.version"),
        ({"baseline": {"version": "text-a"}}, "systems.ours.version"),
        ({"ours": {"version": "text-b"}}, "text-b.*text-a"),
    ],
)
def test_attach_needs_ours_to_match_the_version(app, db, tmp_path, monkeypatch, systems, message):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    add_version(db, "text-a", status="active")
    f = _bench_file(tmp_path, {"systems": systems})
    with pytest.raises(SystemExit, match=message):
        main(["attach-metrics", "text-a", f, "--key", "benchmark"])
    db.expire_all()
    mv = db.scalar(select(ModelVersion).where(ModelVersion.version == "text-a"))
    assert "benchmark" not in (mv.metrics or {})


def test_attach_refuses_other_keys(app, db, tmp_path, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    add_version(db, "text-a", status="active")
    with pytest.raises(SystemExit):
        main(["attach-metrics", "text-a", _bench_file(tmp_path, "{}"), "--key", "overall"])


def test_attach_unknown_version(app, tmp_path, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    f = _bench_file(tmp_path, {"systems": {"ours": {"version": "nope"}}})
    with pytest.raises(SystemExit, match="not found"):
        main(["attach-metrics", "nope", f, "--key", "benchmark"])


@pytest.mark.parametrize(
    "content, message",
    [
        ("[1, 2]", "JSON object"),
        ('{"systems": {"a": NaN}}', "NaN"),
        ('{"systems": {"a": Infinity}}', "NaN"),
        ('{"systems": {"a": 1e999}}', "NaN"),
        ('{"other": 1}', "systems"),
        ('{"systems": []}', "systems"),
        ("not json", "not valid JSON"),
    ],
)
def test_attach_rejects_bad_files(app, db, tmp_path, monkeypatch, content, message):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    add_version(db, "text-a", status="active")
    with pytest.raises(SystemExit, match=message):
        main(["attach-metrics", "text-a", _bench_file(tmp_path, content), "--key", "benchmark"])
    db.expire_all()
    mv = db.scalar(select(ModelVersion).where(ModelVersion.version == "text-a"))
    assert "benchmark" not in (mv.metrics or {})
