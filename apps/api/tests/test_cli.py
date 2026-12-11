import pytest

from moderation_api.cli import main
from moderation_api.db.models import AuditLog, User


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
