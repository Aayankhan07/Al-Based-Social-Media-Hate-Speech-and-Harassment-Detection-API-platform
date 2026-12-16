# Final presentation outline

Each slide names where its content comes from. No number appears on a slide unless it is in that source.

1. Title: project name, team, date.
2. The problem: harmful content in English, Urdu and Roman Urdu; why existing moderators miss Roman Urdu (source: proposal).
3. What we built: one API, three inputs (text, image, thread), explanations, console, extension (source: spec 00, 01).
4. Architecture: diagram (source: spec 01).
5. Data and labelling: datasets table; state that our own comments (`own`) were not collected, so there is no own-data result and no κ (source: final report section 3, `docs/phase-reports/phase1.md`).
6. Results per language: macro-F1 table (source: model card and phase reports 1 and 2).
7. Robustness and bias: two small tables (source: model card, `docs/phase-reports/phase2.md`).
8. Benchmark: the five-system table with latency and cost; state the label-mapping caveat and that Detoxify is English-only (source: `docs/benchmark/2026-12-16.md`; Llama Guard 3, ShieldGemma and cost pending).
9. Live demo 1: console playground: text with highlighted words, an image with regions.
10. Live demo 2: Chrome extension on a YouTube watch page: blurred comment, Why?, Show anyway.
11. Live demo 3: `/evaluation` page.
12. Governance: review queue, shadow, promotion (source: `docs/phase-reports/phase3.md`; the owner review cycle is still pending there).
13. Security and privacy: OWASP review summary and its open findings (source: `docs/security-review.md`).
14. Developer experience: outside-developer time (source: `docs/release/outside-developer-test.md`, pending).
15. Limitations and next steps (source: model card, spec 14).

Backup: a screen recording of demos 1 to 3 in case the network fails (owner records it during Task 18.7).
