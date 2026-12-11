"""Download model artifacts from a private Hugging Face model repo at container start.

Runs before migrations and the server. Does nothing unless TEXT_DETECTOR=onnx (and the
artifact directory has no model.onnx) or IMAGE_DETECTOR=clip (and no fusion_head.pt). The repo
holds `text/` (and optionally `langid/`) and `image/` laid out as in
docs/spec/04-detector-interface.md.

Artifacts are downloaded under one parent directory with the folder names `text/`, `image/`
and `langid/`. A custom IMAGE_MODEL_PATH must therefore end in `image` and share the parent
of the text directory (the repo's folder names are fixed).

Env: TEXT_DETECTOR, TEXT_MODEL_PATH (default ./artifacts/text), IMAGE_DETECTOR,
IMAGE_MODEL_PATH (default ./artifacts/image), SHADOW_TEXT_DETECTOR, SHADOW_TEXT_MODEL_PATH,
HF_MODEL_REPO, HF_TOKEN.

SHADOW_TEXT_DETECTOR=onnx also downloads `text-shadow/` into SHADOW_TEXT_MODEL_PATH (default
./artifacts/text-shadow, same parent as the text directory).
"""

import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path


def fetch(env: Mapping[str, str], download: Callable | None = None) -> str:
    patterns: list[str] = []
    text_dir = Path(env.get("TEXT_MODEL_PATH") or "./artifacts/text")
    image_dir = Path(env.get("IMAGE_MODEL_PATH") or "./artifacts/image")
    shadow_dir = Path(env.get("SHADOW_TEXT_MODEL_PATH") or "./artifacts/text-shadow")
    if env.get("TEXT_DETECTOR", "stub") == "onnx" and not (text_dir / "model.onnx").exists():
        patterns += ["text/*", "text/**", "langid/*"]
    if env.get("IMAGE_DETECTOR", "none") == "clip" and not (image_dir / "fusion_head.pt").exists():
        patterns += ["image/*", "image/**"]
    if (
        env.get("SHADOW_TEXT_DETECTOR", "none") == "onnx"
        and not (shadow_dir / "model.onnx").exists()
    ):
        patterns += ["text-shadow/*", "text-shadow/**"]
    needed = (
        env.get("TEXT_DETECTOR", "stub") == "onnx"
        or env.get("IMAGE_DETECTOR") == "clip"
        or env.get("SHADOW_TEXT_DETECTOR") == "onnx"
    )
    if not needed:
        return "not-needed"
    if not patterns:
        return "present"
    repo = env.get("HF_MODEL_REPO")
    if not repo:
        sys.exit("model artifacts are missing and HF_MODEL_REPO is not set")
    if download is None:
        from huggingface_hub import snapshot_download as download
    root = text_dir.parent if any(p.startswith("text") for p in patterns) else image_dir.parent
    download(
        repo_id=repo,
        repo_type="model",
        token=env.get("HF_TOKEN") or None,
        local_dir=str(root),
        allow_patterns=patterns,
    )
    return "downloaded"


if __name__ == "__main__":
    print("artifacts:", fetch(os.environ))
