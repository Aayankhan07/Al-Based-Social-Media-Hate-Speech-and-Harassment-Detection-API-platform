# Phase 3 report: human review and governance

Working record of Phase 3 results. Every value below is copied from the database, the console or a command's output, or marked **pending**. No numbers are estimated.

Plan: `docs/superpowers/plans/2026-12-10-phase3-review-governance.md`. Spec: `docs/spec/09-review-governance.md`.

Status: **in progress**. Code is in place; the full cycle (exit criterion 1) needs the owner steps in Task 16.

## Review

| measure | value | source |
| --- | --- | --- |
| reviewers (role reviewer/admin) | pending | `users` |
| items reviewed (agreed / overturned / skipped) | pending | `/v1/review/stats` |
| double-reviewed items (κ n) | pending | `/v1/review/stats` |
| Cohen's κ | pending | `/v1/review/stats` |

## Retraining cycle

| step | value | source |
| --- | --- | --- |
| export file and new items (overturned) | pending | `export_review.py` output |
| candidate version | pending | `version.txt` |
| candidate metrics vs active (overall and per-language macro-F1) | pending | `metrics.json` |
| robustness / bias suites passed | pending | `metrics.json` |
| shadow window (dates) | pending | `shadow_predictions` |
| shadow predictions | pending | shadow report |
| agreement with live label | pending | shadow report |
| accuracy on reviewed items (shadow / live, n) | pending | shadow report |
| promotion (date, override note if any) | pending | `audit_log` |
| rollback test (date, result) | pending | `audit_log`, `/health` |

## Governance checks

- `ENFORCE_ACTIVE_VERSION=true` on the Space: pending.
- Purge workflow first run (requests purged): pending.
- Audit log covers model changes, review decisions, key revocations, role changes, deletions, purges: pending (query `SELECT action, count(*) FROM audit_log GROUP BY action`).

## Known gaps

- Only the text detector can run in shadow.
- How many live requests per day the API receives is unknown, so the shadow window length is unknown.
