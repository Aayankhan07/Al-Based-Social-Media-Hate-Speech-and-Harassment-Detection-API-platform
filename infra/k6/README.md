# k6 load test — `POST /v1/moderate/text`

`text.js` ramps to 50 virtual users over 1 minute, holds 3 minutes, ramps down. Thresholds: p95 < 300 ms, error rate < 1 %.

`samples.txt` holds 200 synthetic sentences (English, Roman Urdu, Urdu; 10–60 words) written for this test. It contains no user content. About a third are mildly insulting so the occlusion explanation path is exercised.

## Run

The load key needs a high rate limit, or the run measures 429s:

    docker compose -f infra/docker-compose.yml exec db psql -U postgres -d moderation \
      -c "update api_keys set rate_limit_per_min = 100000 where prefix = '<prefix>'"

With k6 installed:

    make load API_BASE_URL=http://localhost:8000 API_KEY=mk_test_...

Without k6 (Docker; `host.docker.internal` reaches the host's API):

    docker run --rm -v "$PWD":/w -w /w grafana/k6 run \
      -e API_BASE_URL=http://host.docker.internal:8000 -e API_KEY=mk_test_... infra/k6/text.js

Copy `results/latest.json` to `results/<date>-<setup>/text.json`, commit it, and record p50/p95 and RPS in `docs/phase-reports/phase1.md`.
