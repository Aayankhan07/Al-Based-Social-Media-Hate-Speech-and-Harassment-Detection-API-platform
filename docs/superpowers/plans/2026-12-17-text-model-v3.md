# Text model v3: train for the measured weak spots

**Goal:** a text model that catches calm hate, Urdu and Roman Urdu insults and threats, and leaves people who speak against hate alone, without getting worse elsewhere.

## Measured weak spots (`text-xlmr-2026.12.13-f23d`)

- HateCheck (held out, 3,728 cases): harmful caught 0.734, harmless passed 0.546. Implicit hate 0.47, hate with negation 0.39, harmless negation 0.43, counter speech 0.22 to 0.27, disguised spelling 0.58 to 0.74.
- Hard examples (173, with policy): harmful caught 67 of 92, harmless passed 75 of 81.
- Cause: no `harassment` item in Urdu or Roman Urdu, about 1,600 harmless Urdu items, about nine in ten training items English, hate examples mostly with slurs.

## Data

| Set | Use | Licence |
| --- | --- | --- |
| DynaHate | calm and tricky hate with harmless look-alikes | CC BY 4.0 |
| Social Bias Frames | only posts every annotator called an attack on a group; Davidson posts left out | CC BY 4.0 |
| Measuring Hate Speech | only clear scores about a group | CC BY 4.0 |
| Roman Urdu Toxic corpus with its Urdu-script version (72,771 comments) | Roman Urdu and Urdu insults, abuse, everyday text | CC BY 4.0 |
| Multitarget-CONAN | calm hate with answers against it | research only, no redistribution |
| ToxiGen, rated by people | hate without rude words, kind sentences about groups | MIT |
| Urdu Facebook offensive corpus (arXiv 2610.15795) | real Urdu insults and normal comments | MIT |
| `urdu_written`, `english_written` | sentences written for this project: calm hate, threats, insults, anti-hate, negation, harmless look-alikes. Not yet checked by a native speaker | own |

Rejected after reading samples: the FIRE Urdu threat set ("the prime minister asked, should I attack India?" is labelled a threat), `Adnan855570/Urdu_Hate_Speech` and the FIRE 2021 abusive set (many wrong labels). UrduAbuse-50K ("shut up, bastard dog" is labelled not abusive), RU-HSD-30K (news headlines labelled hate), the PeerJ Urdu cyberbullying corpus (words cut to their root forms, so no real sentences), URTOX (machine-translated English, religious debate labelled hate) and Implicit Hate (odd labels) were read and left out too. OLID: unclear licence. Civil Comments: would drown out Urdu again.

`moderation_ml.data.compose` removes every training item whose words equal a dev, test, HateCheck or hard-example text, and caps the large English sets. Urdu and Roman Urdu become about 38% of training (about 199,000 items in all).

## Steps

- [x] Loaders, leak filter, balancing, HateCheck and hard-example runners, tests
- [x] Notebook: trains, compares old and new on the same tests, saves a candidate only
- [ ] Owner checks the Urdu and Roman Urdu sentences
- [x] Upload `data/processed-v3` and the HateCheck file to the private dataset repo
- [ ] Train on Kaggle: `xlm-roberta-base` (MIT) and `cardiffnlp/twitter-xlm-roberta-base` (198M tweets; its page states no licence), same data and settings
- [ ] Compare and decide

## Going live only if

- counter speech, harmless negation, implicit hate and Urdu insults improve on the held-out tests;
- harmless text passed on the hard examples does not drop;
- macro-F1 on the earlier test sets does not drop by more than one point in any language.
