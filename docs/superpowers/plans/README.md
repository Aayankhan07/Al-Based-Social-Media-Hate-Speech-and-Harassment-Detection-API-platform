# Executable plans

One plan per phase. Each plan is task-by-task, test-first, with exact file paths and code. Agents execute them with `superpowers:subagent-driven-development` or `superpowers:executing-plans`.

| phase | plan | status |
| --- | --- | --- |
| 0 Foundation | `2026-12-05-phase0-foundation.md` | ready |
| 1 Text core | `2026-12-05-phase1-text-core.md` | ready |
| 2 Robustness and bias | written at phase start from `docs/spec/08-robustness-bias.md` | pending |
| 3 Review and governance | from `docs/spec/09-review-governance.md` | pending |
| 4 Thread detection | from `docs/spec/06-thread-detector.md` | pending |
| 5 Images and memes | from `docs/spec/07-image-detector.md` | pending |
| 6 Operations and scale | from `docs/spec/11-infra-devops-observability.md` | pending |
| 7 Benchmark, security, release | from `docs/spec/12`, `13`, `10` | pending |

Rule: a phase plan is written only when the previous phase's exit criteria (`docs/spec/14-roadmap-gates.md`) are ticked, using the `superpowers:writing-plans` skill with the referenced spec as input. Later-phase plans depend on artifacts (datasets, model versions) that do not exist before then.
