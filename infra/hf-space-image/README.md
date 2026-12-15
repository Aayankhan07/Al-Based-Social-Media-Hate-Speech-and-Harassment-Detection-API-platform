---
title: Moderation image detector
emoji: 🖼️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8001
pinned: false
---

Image/meme detector (OCR + CLIP fusion) for the moderation API. It is called by the API through `IMAGE_DETECTOR_URL` with `DETECTOR_SHARED_TOKEN`; it is not a public API.

This Space is deployed from `apps/api` (`Dockerfile.image`) by `.github/workflows/deploy-api.yml`; do not edit it here. See `docs/deploy.md` in the source repository.
