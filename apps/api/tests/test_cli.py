import json

import pytest

from moderation_api.cli import main
from moderation_api.db.models import AuditLog, User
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
