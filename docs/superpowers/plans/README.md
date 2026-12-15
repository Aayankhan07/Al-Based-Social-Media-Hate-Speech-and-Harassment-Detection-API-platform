# Executable plans

One plan per phase. Each plan is task-by-task, test-first, with exact file paths and code. Agents execute them with `superpowers:subagent-driven-development` or `superpowers:executing-plans`.

| phase | plan | status |
| --- | --- | --- |
| 0 Foundation | `2026-12-05-phase0-foundation.md` | ready |
| 1 Text core | `2026-12-05-phase1-text-core.md` | ready |
| 2 Robustness and bias | `2026-12-10-phase2-robustness-bias.md` | in progress (retrained model meets the adversarial gate; template FPR gate open) |
| 3 Review and governance | `2026-12-10-phase3-review-governance.md` | in progress (agent tasks done; owner cycle in Task 16 open) |
| 4 Thread detection | `2026-12-10-phase4-thread-detection.md` | in progress (agent tasks done; deploy, k6 and latency open) |
| 5 Images and memes | `2026-12-10-phase5-images-memes.md` | in progress (live, AUROC gate met; own memes, Urdu OCR check and latency open) |
| 6 Operations and scale | from `docs/spec/11-infra-devops-observability.md` | pending |
| 7 Benchmark, security, release | from `docs/spec/12`, `13`, `10` | pending |

Rule (exception: Phase 5 was planned early by owner decision, see `14-roadmap-gates.md`): a phase plan is written only when the previous phase's exit criteria (`docs/spec/14-roadmap-gates.md`) are ticked, using the `superpowers:writing-plans` skill with the referenced spec as input. Later-phase plans depend on artifacts (datasets, model versions) that do not exist before then.
