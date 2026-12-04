# 00 — Overview

## What we are building

A **moderation API platform**: a web service that other applications call to check social media content for hate speech and harassment. It returns a label, a confidence score, the targeted group, a severity, a recommended action, and an explanation (the words or image regions behind the decision). Developers register, receive an API key, test the API in a playground, read auto-generated docs, and report wrong labels through a feedback endpoint.

Approved architecture: **Option 3 — API platform** (see `Project-Proposal.pdf`, section 4).

## Scope

| Dimension | In scope | Later / out of scope |
| --- | --- | --- |
| Languages | English, Urdu (Urdu script), Roman Urdu (`ur-Latn`) | Hinglish and others, by adding data and retraining |
| Content | Single text; images and memes; conversation threads | Audio, video |
| Clients | REST API, developer console, Chrome extension showcase | Mobile SDKs |
| Hosting | Free tier first (CPU inference), GPU later by configuration | Multi-region |

## Product principles

1. **API is the product.** Everything else (console, extension) is a client of the public API and uses only public endpoints.
2. **Explain every decision.** No response without `explanation` and `model_version`.
3. **Detectors are plug-ins.** Text, image and thread detectors implement one interface and are registered by configuration.
4. **Measure, do not claim.** Latency, throughput, accuracy per language, robustness under attack and identity-term bias are measured and published.
5. **Humans stay in the loop.** Feedback and review decisions feed retraining; new models are shadow-tested before activation.
6. **Free tier first.** Everything runs on a laptop with Docker and on free hosting; GPU is a deployment change, not a rewrite.

## Labels

Four mutually exclusive labels per item:

| Label | Meaning |
| --- | --- |
| `hate` | Attacks or dehumanises a person or group because of a protected attribute (religion, ethnicity, nationality, gender, sexual orientation, disability, caste) |
| `offensive` | Profanity, insults or vulgarity not aimed at a protected attribute |
| `harassment` | Targeted abuse, threats or intimidation aimed at an individual, including repeated targeting across a thread |
| `neutral` | None of the above |

Target groups (multi-label, may be empty): `religion`, `ethnicity`, `nationality`, `gender`, `sexual_orientation`, `disability`, `caste`, `political`, `other`.

## Success criteria for the whole project

- Macro-F1 per language reported on held-out test sets **and** on our own labelled real comments.
- p95 latency under 300 ms for `/v1/moderate/text` on CPU; 50 requests/second sustained in a load test.
- Accuracy drop under the adversarial test suite under 10 percentage points.
- Identity-term false-positive rate published.
- One complete retraining cycle driven by real feedback, with shadow deployment before activation.
- Public benchmark against Detoxify, Llama Guard 3 and ShieldGemma on the same test set.
- An outside developer can integrate from the docs alone in under 30 minutes.

## Glossary

- **Detector** — a model behind the `Detector` interface (text, image or thread).
- **Model version** — immutable identifier of a trained artifact, e.g. `text-xlmr-2026.12.05-a3f1`.
- **Shadow mode** — a model version that runs on live traffic and logs its outputs but does not affect responses.
- **Review item** — a request routed to a human reviewer.
- **Policy** — the mapping from label and scores to severity and recommended action.
