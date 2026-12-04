"""Download model artifacts from a private Hugging Face model repo at container start.

Runs before migrations and the server. Does nothing unless TEXT_DETECTOR=onnx and the
artifact directory has no model.onnx. The repo holds `text/` (and optionally `langid/`)
laid out as in docs/spec/04-detector-interface.md.

Env: TEXT_DETECTOR, TEXT_MODEL_PATH (default ./artifacts/text), HF_MODEL_REPO, HF_TOKEN.
"""

import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path


def fetch(env: Mapping[str, str], download: Callable | None = None) -> str:
    if env.get("TEXT_DETECTOR", "stub") != "onnx":
        return "not-needed"
    text_dir = Path(env.get("TEXT_MODEL_PATH") or "./artifacts/text")
    if (text_dir / "model.onnx").exists():
        return "present"
    repo = env.get("HF_MODEL_REPO")
    if not repo:
        sys.exit(f"{text_dir}/model.onnx is missing and HF_MODEL_REPO is not set")
    if download is None:
        from huggingface_hub import snapshot_download as download
    download(
        repo_id=repo,
        repo_type="model",
        token=env.get("HF_TOKEN") or None,
        local_dir=str(text_dir.parent),
        allow_patterns=["text/*", "text/**", "langid/*"],
    )
    return "downloaded"


if __name__ == "__main__":
    print("artifacts:", fetch(os.environ))
