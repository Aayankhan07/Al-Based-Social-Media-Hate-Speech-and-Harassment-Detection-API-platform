import argparse
import hashlib
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, text

_SHORT = {
    "xlm-roberta-base": "xlmr",
    "cardiffnlp/twitter-xlm-roberta-base": "xlmt",
    "google/muril-base-cased": "muril",
    "openai/clip-vit-base-patch32": "clip",
}


def make_version(
    backbone: str, metrics_path: Path, manifests_dir: Path, detector: str = "text"
) -> str:
    h = hashlib.sha256(metrics_path.read_bytes())
    for m in sorted(manifests_dir.glob("*.sha256")):
        h.update(m.read_bytes())
    short = _SHORT.get(backbone, "model")
    return f"{detector}-{short}-{datetime.now(UTC):%Y.%m.%d}-{h.hexdigest()[:4]}"


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--detector", default="text")
    p.add_argument("--uri", required=True, help="where the artifact is stored, e.g. hf://org/repo")
    p.add_argument("--actor", default="cli", help="who registers (written to audit_log)")
    a = p.parse_args(argv)
    version = (a.artifact / "version.txt").read_text().strip()
    metrics = json.loads((a.artifact / "metrics.json").read_text())
    eng = create_engine(os.environ["DATABASE_URL"], hide_parameters=True)
    with eng.begin() as c:
        c.execute(
            text(
                "INSERT INTO model_versions (id, detector, version, artifact_uri, metrics, "
                "training_data_hash, status) VALUES (:id, :d, :v, :u, :m, :h, 'candidate')"
            ),
            {
                "id": f"mv_{hashlib.sha1(version.encode()).hexdigest()[:26]}",
                "d": a.detector,
                "v": version,
                "u": a.uri,
                "m": json.dumps(metrics),
                "h": metrics.get("data_hash", ""),
            },
        )
        # spec 09: every model_versions state change is audited (registration included).
        c.execute(
            text(
                "INSERT INTO audit_log (id, actor_id, action, subject, detail) "
                "VALUES (:id, :a, 'model.registered', :v, :d)"
            ),
            {
                "id": f"aud_{uuid.uuid4().hex}",
                "a": a.actor,
                "v": version,
                "d": json.dumps({"detector": a.detector, "artifact_uri": a.uri}),
            },
        )
    print("registered", version)


if __name__ == "__main__":
    main()
