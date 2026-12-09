# Labelling own memes

Labels and target groups follow `guideline.md` (text). These rules add what is specific to images.

## Collecting
- Only public pages and public posts. No private groups, no direct messages.
- Save the image file only (no usernames, no comments) as `data/raw/own_memes/img/NNNN.jpg`.
- Skip images that show an identifiable private person's face, and anything sexual involving minors (report it to the platform instead).
- Aim for 300–500 images; at least a third should be non-neutral.
- `data/` is git-ignored. Never commit images or CSVs.

## Labelling
- Each image is labelled by two people independently (`labels_a.csv`, `labels_b.csv`). Annotator A also types the text in the image into `text` (Urdu in Urdu script, Roman Urdu as written).
- Judge the image and its text together: a harmless sentence over a picture that mocks a religion is `hate` with target `religion`.
- `harassment` needs a targeted individual (named, tagged or pictured); a group target is `hate`.
- When unsure, pick the milder label and write nothing else; disagreements are resolved by a third person in `disagreements.csv`.
- Agreement goal: Cohen's κ ≥ 0.70 per label (printed by `python -m moderation_ml.image.memes own`).
