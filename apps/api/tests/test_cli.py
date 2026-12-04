from moderation_api.cli import main


def test_cli_creates_user_and_key(app, capsys, monkeypatch):
    monkeypatch.setattr("moderation_api.cli._session_factory", lambda: app.state.session_factory)
    main(["create-user", "--id", "u_cli", "--email", "cli@example.com"])
    main(["create-key", "--user-id", "u_cli", "--name", "dev", "--env", "test"])
    assert "mk_test_" in capsys.readouterr().out
