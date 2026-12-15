#!/usr/bin/env sh
# Regenerate apps/api/requirements.lock for Linux x86_64 / Python 3.12 (the deploy target).
# uv resolves for that platform from any host, so a Windows or macOS machine still gets the
# Linux set (uvicorn[standard] pulls uvloop only on Linux). No Docker needed.
# Needs uv on PATH (pip install uv) or set UV=/path/to/uv.
set -eu
cd "$(dirname "$0")/.."
"${UV:-uv}" pip compile pyproject.toml -o requirements.lock \
  --python-platform x86_64-unknown-linux-gnu --python-version 3.12 \
  --no-emit-index-url --no-strip-extras
