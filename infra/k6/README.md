# k6 load test — `POST /v1/moderate/text`

`text.js` ramps to 50 virtual users over 1 minute, holds 3 minutes, ramps down. Thresholds: p95 < 300 ms, error rate < 1 %.

`samples.txt` holds 200 synthetic sentences (English, Roman Urdu, Urdu; 10–60 words) written for this test. It contains no user content. About a third are mildly insulting so the occlusion explanation path is exercised.

## Run

The load key needs a high rate limit, and the API needs `IP_RATE_LIMIT_PER_MIN=0` (k6 sends from one address; the default is 200 requests per minute per address), or the run measures 429s:

    docker compose -f infra/docker-compose.yml exec db psql -U postgres -d moderation \
      -c "update api_keys set rate_limit_per_min = 100000 where prefix = '<prefix>'"

With k6 installed:

    make load API_BASE_URL=http://localhost:8000 API_KEY=mk_test_...

Without k6 (Docker; `host.docker.internal` reaches the host's API):

    docker run --rm -v "$PWD":/w -w /w grafana/k6 run \
      -e API_BASE_URL=http://host.docker.internal:8000 -e API_KEY=mk_test_... infra/k6/text.js

Copy `results/latest.json` to `results/<date>-<setup>/text.json`, commit it, and record p50/p95 and RPS in `docs/phase-reports/phase1.md`.

## Image endpoint — `POST /v1/moderate/image`

`image.js` sends one image per request, one virtual user, sequentially, so it measures per-image latency rather than throughput. Thresholds: p95 < 2 s, error rate < 1 %. Each iteration picks a random image from `IMAGES`.

Environment variables:

- `API_BASE_URL` — API root (default `http://localhost:8000`).
- `API_KEY` — API key sent as `Authorization: Bearer`.
- `IMAGES` — comma-separated local image paths, e.g. `/abs/path/data/k6-images/a.jpg,/abs/path/data/k6-images/b.png`. k6 `open()` resolves relative paths against the script directory, so use absolute paths or `../../data/k6-images/a.jpg`. Required; the script fails at start without it.
- `ITERATIONS` — number of requests (default 100).
- `SUMMARY_PATH` — optional output path for the summary JSON (default `infra/k6/results/latest-image.json`).

Images come from git-ignored `data/` (synthetic images or Hateful Memes dev images). Never commit them, and never commit raw user content.

    k6 run -e API_BASE_URL=http://localhost:8000 -e API_KEY=mk_test_... \
      -e IMAGES=../../data/k6-images/a.jpg,../../data/k6-images/b.jpg -e ITERATIONS=100 infra/k6/image.js

Check the result with `k6 inspect -e IMAGES=../../data/k6-images/a.jpg infra/k6/image.js` (parses the script without sending requests). Server-side `latency_ms` p50/p95 for `endpoint = 'image'` in the same window is the figure to record in `docs/phase-reports/phase5.md`.

## Image detector on GPU (Phase 6)

The one-off GPU demonstration reuses `image.js` against an API that points `IMAGE_DETECTOR_URL` at the GPU host. The steps are in `docs/deploy.md` section 7.7. Save the summary as `results/<date>-gpu/image.json`.
