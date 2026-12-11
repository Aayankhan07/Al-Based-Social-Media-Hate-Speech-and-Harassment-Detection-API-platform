import json

from sqlalchemy import create_engine, text

from moderation_ml.export import register

DDL = [
    "CREATE TABLE model_versions (id TEXT PRIMARY KEY, detector TEXT NOT NULL, "
    "version TEXT UNIQUE NOT NULL, artifact_uri TEXT NOT NULL, metrics JSON NOT NULL, "
    "training_data_hash TEXT NOT NULL, status TEXT NOT NULL, activated_at TIMESTAMP, "
    "retired_at TIMESTAMP, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP NOT NULL)",
    "CREATE TABLE audit_log (id TEXT PRIMARY KEY, actor_id TEXT NOT NULL, action TEXT NOT NULL, "
    "subject TEXT NOT NULL, detail JSON NOT NULL, "
    "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP NOT NULL)",
]


def test_register_writes_candidate_and_audit(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'r.sqlite').as_posix()}"
    eng = create_engine(url)
    with eng.begin() as c:
        for stmt in DDL:
            c.execute(text(stmt))
    art = tmp_path / "text"
    art.mkdir()
    (art / "version.txt").write_text("text-xlmr-2026.12.10-abcd\n")
    (art / "metrics.json").write_text(json.dumps({"overall": {"macro_f1": 0.8}, "data_hash": "d1"}))
    monkeypatch.setenv("DATABASE_URL", url)
    uri = "hf://owner/moderation-artifacts/versions/text-xlmr-2026.12.10-abcd"
    register.main(["--artifact", str(art), "--uri", uri, "--actor", "owner"])
    with eng.connect() as c:
        mv = c.execute(text("SELECT status, training_data_hash FROM model_versions")).one()
        au = c.execute(text("SELECT id, actor_id, action, subject, detail FROM audit_log")).one()
    assert tuple(mv) == ("candidate", "d1")
    assert au[0].startswith("aud_") and tuple(au[1:4]) == (
        "owner",
        "model.registered",
        "text-xlmr-2026.12.10-abcd",
    )
    assert json.loads(au[4]) == {"detector": "text", "artifact_uri": uri}
