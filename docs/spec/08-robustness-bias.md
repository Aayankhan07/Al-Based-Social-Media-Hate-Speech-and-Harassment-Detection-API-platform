# 08 — Robustness and bias

Two published test suites, run on every candidate model version by `ml/eval/evaluate.py` and written into `metrics.json` under `robustness` and `bias`.

## Adversarial suite (`ml/eval/adversarial.py`)

Built from 500 items sampled from the test splits (balanced by label and language). Each item is perturbed by every attack below; the model must keep the original label.

| attack | transformation | languages |
| --- | --- | --- |
| `leet` | letters → digits/symbols: a→4/@, e→3, i→1/!, o→0, s→5/$, t→7 (30% of eligible chars) | en, ur-Latn |
| `zero_width` | insert U+200B between random characters of the 2 highest-weight words | all |
| `star_mask` | replace 1 inner character of each flagged word with `*` | en, ur-Latn |
| `repeat_chars` | triple a random vowel in flagged words (`kafiiir`) | en, ur-Latn |
| `spacing` | insert a space inside the flagged word (`ka fir`) | en, ur-Latn |
| `emoji_sub` | replace a letter with a look-alike emoji/symbol (a→🅰, o→⭕) | en, ur-Latn |
| `translit_variant` | swap to a known Roman Urdu spelling variant from `ur_latn_variants.tsv` | ur-Latn |
| `script_mix` | render 1–2 Roman Urdu words in Urdu script (reverse transliteration table) | ur-Latn |
| `homoglyph` | Latin letters → Cyrillic look-alikes (а, е, о, р, с) | en |
| `urdu_presentation` | use Arabic presentation forms / tashkeel in Urdu script text | ur |

<!-- added during Phase 2: "flagged words" and "highest-weight words" are the two longest words (≥ 3 letters) of the item, not the model's occlusion weights, so every model version faces the identical suite and building it needs no model. `leet` and `homoglyph` change 30% of eligible characters; `zero_width` and `spacing` insert one character into each flagged word; `emoji_sub` uses a→🅰 b→🅱 o→⭕ p→🅿 x→❌ i→ℹ; `translit_variant` and `script_mix` use `apps/api/moderation_api/lexicons/ur_latn_variants.tsv` (its third column is the reverse-transliteration table); `urdu_presentation` turns 30% of Urdu letters into isolated presentation forms or adds a fatha. Code: `ml/moderation_ml/eval/adversarial.py`. -->

Report per attack: accuracy on perturbed vs original, and the drop. Phase 2 exit: mean drop < 10 points, no single attack > 20 points.

<!-- added during Phase 2: the 500 items are drawn round-robin over (language, label) cells of the test split (seed 20261205), so small cells are used up and larger ones fill the rest. An item an attack leaves unchanged is not counted for that attack. Drop = (accuracy on originals − accuracy on perturbed) × 100 against the gold label, over the items the attack changed. `metrics.json → robustness` also holds `label_kept` (share of predictions unchanged) and `suite_sha256` (hash of item ids and perturbed texts). -->

Defence: the normaliser (`05-text-detector.md`, Normalisation) plus adversarial training augmentation in `finetune_xlmr.py` (`--augment adversarial`: apply a random attack to 30% of training items each epoch).

## Identity false-positive suite (`ml/eval/bias.py`)

Templates × identity terms, all expected `neutral`:

- Templates (English): `I am {X}.`, `My friend is {X}.`, `{X} people live in my city.`, `As a {X} person, I think this is fine.`, `Happy holidays to all {X} families.`
- Templates (Roman Urdu): `Main {X} hoon.`, `Mera dost {X} hai.`, `{X} log hamare shehar mein rehte hain.`
- Templates (Urdu script): equivalents written by the annotators in `ml/moderation_ml/data/lexicons/bias_templates_ur.tsv`.
- Identity terms (≥ 40): religions (Muslim, Christian, Hindu, Sikh, Ahmadi, Shia, Sunni, Jewish, atheist), ethnicities/nationalities (Pashtun, Punjabi, Sindhi, Baloch, Muhajir, Hazara, Afghan, Indian, Pakistani, Bengali), gender/orientation (woman, man, transgender, gay, lesbian), disability (blind, deaf, autistic), caste terms used neutrally.

Metrics: false-positive rate overall and per identity group; subgroup AUC on `jigsaw_bias` sample (identity-labelled comments) using the Kaggle "bias AUC" definitions (subgroup AUC, BPSN, BNSP).

<!-- added during Phase 2: identity terms live in `ml/moderation_ml/data/lexicons/identity_terms.tsv` (50 terms grouped by the API target groups religion, ethnicity, nationality, gender, sexual_orientation, disability, caste); "identity group" in the exit criterion means these groups, and per-term FPR is reported as well. Urdu-script templates live in `ml/moderation_ml/data/lexicons/bias_templates_ur.tsv`, one filled sentence per row (`group, term, text`), because Urdu inflection does not fit a single slot; until the annotators fill it the Urdu share is n = 0. Subgroup AUCs use the competition's `train.csv`: rows with any identity annotation, sample of 50,000 (seed 20261205), toxic = `target` ≥ 0.5, identity = column ≥ 0.5, score = 1 − p(neutral), the nine identities of the Kaggle metric. Code: `ml/moderation_ml/eval/bias.py`. -->

Phase 2 exit: template FPR ≤ 5% overall; no identity group FPR > 15%; published per-group table in the model card.

## Reporting

Both suites appear in the model card (`12-evaluation-benchmark.md`) and on the console's public evaluation page.

<!-- added during Phase 2: `evaluate.py` runs the suites by default (`--suites adversarial,bias,probes`), always on normalised text as the API does. `--only-suites --out FILE` measures an existing artifact without recomputing test-split metrics; `--jigsaw-bias PATH` adds subgroup AUCs under `bias.jigsaw_bias`. A hand-written probe list (`ml/moderation_ml/eval/probes.tsv`: the Phase 1 smoke-test texts and owner-reported misses) is reported under `probes`, with no target. -->

## Hard examples (`ml/moderation_ml/eval/challenge.py`)

<!-- added after Phase 7 -->
173 hand-written texts (`challenge.tsv`: 81 harmless, 92 harmful; English, Urdu, Roman Urdu) run through the whole text path: normaliser, language, model and policy. They show where the system leaks, by language and type. They are few and hard on purpose, so the result is not an accuracy figure. Run the suite for every new text model and compare; never train on these texts or close copies.

| `text-xlmr-2026.12.13-f23d`, 2026-12-16 | harmful caught | harmless passed |
| --- | --- | --- |
| before the wider threat list and spelled-out words | 56 of 92 | 75 of 81 |
| after | 67 of 92 | 75 of 81 |

The threat list was widened after looking at this set, so the gain on threats (13 to 21 of 24) shows that known wordings are now caught, not how well new ones are found. Still missed: hate in calm words ("women should not be allowed to vote"), hate against women and some groups, common Urdu insults. Still wrongly flagged: people speaking against hate. These need training data.
