# 14 — Roadmap and gates

No calendar deadlines. A phase ends when every exit criterion is met and verified by someone other than the person who did the work. Phases run in order; within a phase, tracks marked ∥ can run in parallel by different people or agents.

Each phase has an executable plan in `docs/superpowers/plans/`. Phase 0 and Phase 1 plans exist now. Later plans are written with the writing-plans skill at the start of that phase, from the spec sections referenced below.

## Phase 0 — Foundation

Plan: `docs/superpowers/plans/2026-12-05-phase0-foundation.md`

Deliverables: repo scaffold, API skeleton with stub detector and full request pipeline (auth, rate limit, policy, logging, errors), Postgres schema + migrations, Docker Compose, CI, Makefile, `.env.example`, README.

Exit criteria:
- [ ] `docker compose up` brings up db + api; `GET /health` returns 200 with `text: ok` (stub).
- [ ] `POST /v1/moderate/text` works end to end with the stub, returns the full contract, logs a `requests` row.
- [ ] 401/413/422/429 paths tested; problem+json shape verified.
- [ ] `make test` ≥ 85% coverage; CI green on `main`.
- [ ] A new developer can run the project from README in under 15 minutes.

## Phase 1 — Text core (the first usable product)

Plan: `docs/superpowers/plans/2026-12-05-phase1-text-core.md`

Tracks: ∥ A data + labelling · ∥ B training + export · ∥ C ONNX detector + explanations in API · ∥ D console (keys, playground, usage, docs) · ∥ E load test + free-tier deploy.

Exit criteria:
- [ ] `own` dataset labelled, κ ≥ 0.70 per label, manifest committed.
- [ ] Baseline and XLM-R metrics in `metrics.json`; targets: macro-F1 ≥ 0.75 en, ≥ 0.70 ur, ≥ 0.65 ur-Latn on held-out; `own` reported.
- [ ] `charngram` langid ≥ 97% three-way accuracy.
- [ ] API serves the int8 ONNX model with occlusion spans; p95 < 300 ms at 50 req/s in k6 on the deployed free tier (or on a 2-vCPU container if the free tier cannot sustain it, documented).
- [ ] Console: sign-in, create/revoke keys, playground text tab with span highlighting, usage chart, docs page. Playwright tests pass.
- [ ] Public URL for API and console; quickstart verified by one person outside the team.

## Phase 2 — Robustness and bias

Spec: `08-robustness-bias.md`, normalisation in `05`.
Plan: `docs/superpowers/plans/2026-12-10-phase2-robustness-bias.md`

Deliverables: full normaliser with `OffsetMap`, Roman Urdu variant lexicon, adversarial suite, bias suite, adversarial augmentation flag, retrained model version.

Exit criteria:
- [x] Mean adversarial drop < 10 points; no attack > 20. — `text-xlmr-2026.12.13-f23d`: mean 0.8, worst spacing 3.44.
- [ ] Template FPR ≤ 5% overall, no group > 15%; per-group table in `metrics.json`. — not met: overall 0.055, sexual_orientation 0.344 (see `docs/phase-reports/phase2.md`).
- [x] Spans still map to original offsets after every normalisation step (property tests).

## Phase 3 — Human review and governance

Spec: `09-review-governance.md`, `03` (review_items, model_versions, shadow_predictions, audit_log).

Deliverables: review endpoints and console page, second-reviewer agreement, feedback → review items, model registry CLI, shadow runner, promotion rules, `ENFORCE_ACTIVE_VERSION`, audit log, `DELETE /v1/requests/{id}`, retention purge job.

Exit criteria:
- [ ] One full cycle: ≥ 300 reviewed items → `export_review.py` → retrain → register candidate → shadow ≥ 1,000 predictions → shadow report → promote → rollback tested.
- [ ] Reviewer κ displayed; audit log complete for every state change.

## Phase 4 — Thread detection

Spec: `06-thread-detector.md`.
Plan: `docs/superpowers/plans/2026-12-10-phase4-thread-detection.md`

Exit criteria:
- [ ] `/v1/moderate/thread` live; patterns and offender attribution tested on synthetic and (if obtained) Instagram sessions. — tested on synthetic sessions (Instagram not obtained); not yet deployed (owner).
- [ ] Session-level F1 ≥ 0.70 or documented failure analysis; p95 < 1.5 s for 50 messages. — F1 0.703 on a 300-session synthetic sample, with failure analysis (`docs/phase-reports/phase4.md`); p95 8.2 s on laptop CPU, Space not measured yet.
- [x] Console playground thread tab with graph view.

## Phase 5 — Images and memes

Plan: `docs/superpowers/plans/2026-12-10-phase5-images-memes.md`

<!-- added 2026-12-10 --> The project owner chose to run Phase 5 before Phases 2–4, with Phase 1 deployed but its `own` dataset, outside quickstart test and load target still open. Phase 5 needs only the Phase 1 text detector.

Spec: `07-image-detector.md`.

Exit criteria:
- [ ] `/v1/moderate/image` live with OCR (en + ur), CLIP fusion, spans + regions. — live; Urdu OCR not yet checked on a real meme.
- [ ] AUROC ≥ 0.75 on Hateful Memes dev; `own_memes` (300–500) labelled and reported; p95 < 2 s. — AUROC 0.7505 met; `own_memes` not labelled; p95 10.1 s on the laptop (`docs/phase-reports/phase5.md`).
- [x] Playground image tab with region overlay.

## Phase 6 — Operations and scale

Spec: `11-infra-devops-observability.md`.

Plan: `docs/superpowers/plans/2026-12-10-phase6-ops-scale.md`

Exit criteria:
- [ ] `/metrics`, Grafana dashboard, alerts configured; drift monitor has ≥ 4 weekly samples plotted.
- [ ] Image detector in its own container via `HttpDetector`; `RATE_LIMIT_BACKEND=postgres` works with 2 API replicas.
- [ ] GPU deployment of the image detector demonstrated once (can be torn down after).
- [ ] `usage_daily` materialised nightly; `/v1/usage` reads it.

## Phase 7 — Benchmark, security, release

Spec: `12-evaluation-benchmark.md`, `13-privacy-security.md`, `10` (extension, evaluation page).

Exit criteria:
- [ ] Benchmark table for Detoxify, Llama Guard 3, ShieldGemma, baseline, ours — on the same test set and adversarial suite, with latency and cost.
- [ ] Model card generated and published on `/evaluation`.
- [ ] OWASP API checklist completed; `pip-audit`/`npm audit` clean or triaged.
- [ ] Chrome extension demo works on a live YouTube page.
- [ ] An outside developer integrates from the docs alone in under 30 minutes (timed).
- [ ] Final report and presentation.

## Optional extensions (after Phase 7)

Hinglish as a fourth language; audio notes (Whisper → text detector); counterspeech suggestion for reviewers; learned session model for threads; integrated-gradients explanations.
