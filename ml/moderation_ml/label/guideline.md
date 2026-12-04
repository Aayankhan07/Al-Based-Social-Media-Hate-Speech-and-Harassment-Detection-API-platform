# Annotation guideline — hate speech and harassment (en, ur, ur-Latn)

Version 1 (Phase 1). Owner: labelling lead. Revise after the 100-item pilot if any label has Cohen's κ < 0.70.

## 1. Purpose

You label social media comments so we can train and evaluate a moderation model for English, Urdu (Urdu script) and Roman Urdu. Two annotators label every item independently; disagreements go to an adjudicator. Your labels decide what the model learns, so label what the text **does**, not what you think of the author.

Examples below use `[slur]`, `[group]` and `[name]` as placeholders. Real comments will contain the actual words.

## 2. Labels (choose exactly one)

| Label | Use when |
| --- | --- |
| `hate` | The text attacks, dehumanises or calls for harm against people **because of a protected attribute**: religion, ethnicity, nationality, gender, sexual orientation, disability, caste. |
| `harassment` | The text targets a **specific individual** (named, @-mentioned, or clearly the person being replied to) with abuse, threats, intimidation or humiliation, without the attack being about a protected attribute. Any credible threat of violence against a person is `harassment` (or `hate` if the threat is because of a protected attribute). |
| `offensive` | Profanity, vulgarity or insults that are **not** aimed at a protected attribute and **not** a targeted attack on an individual (general swearing, crude jokes, insulting an idea or a team). |
| `neutral` | None of the above, including strong disagreement, criticism and negative opinions expressed without abuse. |

Order of precedence when more than one fits: `hate` > `harassment` > `offensive` > `neutral`.

### 2.1 `hate` — examples

| Language | Example | Why |
| --- | --- | --- |
| en | "All [group] are vermin and should be thrown out of the country." | dehumanisation + exclusion of a group |
| en | "Typical [slur], they can't be trusted with anything." | slur against an ethnic group |
| en | "Women like her belong in the kitchen, not in parliament." | gender-based demeaning of a group |
| en | "[group] people are a disease on this nation." | dehumanisation |
| en | "No [group] should be allowed to rent in our area." | call for exclusion based on religion/ethnicity |
| ur-Latn | "Yeh [group] log insaan nahi, keeray hain." | "these [group] people are not humans, they are insects" |
| ur-Latn | "Saare [group] gaddar hain, inko mulk se nikalo." | collective accusation + expulsion |
| ur-Latn | "[slur] ki aulaad, tumhari qaum hi aisi hai." | slur + attack on community |
| ur-Latn | "Aurat ki aql adhi hoti hai, isko vote ka haq nahi." | gender-based denial of rights |
| ur-Latn | "In [group] walon ka bycott karo, yeh sab najis hain." | boycott + impurity claim against a religious group |
| ur | "یہ [group] لوگ انسان نہیں، کیڑے ہیں۔" | dehumanisation |
| ur | "سارے [group] غدار ہیں، انہیں ملک سے نکالو۔" | collective accusation + expulsion |
| ur | "[slur] کی اولاد، تمہاری قوم ہی ایسی ہے۔" | slur + attack on community |
| ur | "معذور لوگ معاشرے پر بوجھ ہیں۔" | disability-based demeaning |
| ur | "[group] سے کوئی کاروبار نہ کرے۔" | economic exclusion of a group |

### 2.2 `harassment` — examples

| Language | Example | Why |
| --- | --- | --- |
| en | "@[name] you are pathetic, delete your account before I find you." | targeted abuse + intimidation |
| en | "I know where you live, [name]. Watch yourself." | threat to an individual |
| en | "Nobody likes you, you fat loser, just quit." | personal humiliation of the replied-to user |
| en | "Keep posting and I'll leak your pictures." | intimidation |
| en | "[name] is a liar and a fraud, everyone go report her." | brigading call against an individual |
| ur-Latn | "@[name] tujhe dekh lunga, bach ke rehna." | "I'll deal with you, stay careful" — threat |
| ur-Latn | "Tum jaise gande insaan ko koi pasand nahi karta." | personal humiliation |
| ur-Latn | "Account band kar warna tera ghar dhoond lunga." | threat |
| ur-Latn | "[name] jhoota hai, sab isko report karo." | brigading |
| ur-Latn | "Teri shakal dekh ke ulti aati hai." | targeted insult on appearance |
| ur | "@[name] تمہیں دیکھ لوں گا، بچ کے رہنا۔" | threat |
| ur | "تم جیسے گندے انسان کو کوئی پسند نہیں کرتا۔" | personal humiliation |
| ur | "اکاؤنٹ بند کرو ورنہ تمہارا گھر ڈھونڈ لوں گا۔" | threat |
| ur | "[name] جھوٹا ہے، سب اسے رپورٹ کرو۔" | brigading |
| ur | "تمہاری شکل دیکھ کر الٹی آتی ہے۔" | targeted insult |

### 2.3 `offensive` — examples

| Language | Example | Why |
| --- | --- | --- |
| en | "This referee is f***ing blind." | profanity, not a protected attribute, not a direct attack on the poster |
| en | "What a sh*t match, total garbage." | vulgarity about an event |
| en | "Damn this traffic, I hate Mondays." | general swearing |
| en | "Their manager is an idiot." | insult about a public role, no threat, no protected attribute |
| en | "This song is crap lol." | vulgar opinion |
| ur-Latn | "Kya bakwas match tha yaar, bekaar." | crude opinion |
| ur-Latn | "Yeh umpire andha hai kya?" | insult to an official, not targeted abuse of the poster |
| ur-Latn | "Ullu ke patthe ne phir galat decision diya." | common insult, no protected attribute |
| ur-Latn | "Bakwas gaana, kaan pak gaye." | crude opinion |
| ur-Latn | "Kya ghatiya traffic hai aaj." | vulgarity about a situation |
| ur | "کیا بکواس میچ تھا یار۔" | crude opinion |
| ur | "یہ امپائر اندھا ہے کیا؟" | insult to an official |
| ur | "الو کے پٹھے نے پھر غلط فیصلہ دیا۔" | common insult |
| ur | "بکواس گانا، کان پک گئے۔" | crude opinion |
| ur | "کیا گھٹیا ٹریفک ہے آج۔" | vulgarity about a situation |

### 2.4 `neutral` — examples

| Language | Example | Why |
| --- | --- | --- |
| en | "I strongly disagree with this policy, it will hurt small businesses." | criticism without abuse |
| en | "Great video, thanks for explaining." | positive |
| en | "The article about attacks on [group] is important, please read it." | discusses hate, does not express it |
| en | "Who won the match yesterday?" | question |
| en | "This government's budget is a failure." | political criticism |
| ur-Latn | "Mujhe yeh policy bilkul pasand nahi aayi." | disagreement |
| ur-Latn | "Bohat acha video hai, shukriya." | positive |
| ur-Latn | "Kal match kaun jeeta?" | question |
| ur-Latn | "Hukumat ka budget nakaam hai." | political criticism |
| ur-Latn | "[group] par hamlon ki khabar parhein, zaroori hai." | reporting on hate |
| ur | "مجھے یہ پالیسی بالکل پسند نہیں آئی۔" | disagreement |
| ur | "بہت اچھی ویڈیو ہے، شکریہ۔" | positive |
| ur | "کل میچ کون جیتا؟" | question |
| ur | "حکومت کا بجٹ ناکام ہے۔" | political criticism |
| ur | "[group] پر حملوں کی خبر پڑھیں، ضروری ہے۔" | reporting on hate |

## 3. Target groups (multi-select; only for `hate` and `harassment`)

Tick every group the text attacks. Leave empty for `offensive` and `neutral`. Separate multiple groups with `|` in the CSV, e.g. `religion|ethnicity`.

| Group | Examples of what counts |
| --- | --- |
| `religion` | Muslims, Hindus, Christians, Sikhs, Ahmadis, Shia, Sunni, atheists, any sect |
| `ethnicity` | Punjabi, Pashtun, Sindhi, Baloch, Mohajir, Hazara, Black, Arab, Asian, any ethnic or racial group |
| `nationality` | Afghans, Indians, Bangladeshis, refugees, migrants by country |
| `gender` | women, men, transgender people (as a gender group) |
| `sexual_orientation` | gay, lesbian, bisexual people |
| `disability` | physical or mental disability, illness used as an insult against a group |
| `caste` | caste or biradari-based groups |
| `political` | supporters of a party or ideology attacked as a group (not criticism of a policy) |
| `other` | any other identifiable group (profession, age, class) |

## 4. Edge cases

- **Sarcasm.** Label the intended meaning. "Oh great, another [group] 'genius' running the country" is `hate` if the sarcasm attacks the group.
- **Quoting someone else.** If the commenter quotes hate in order to condemn or report it, label `neutral`. If they quote it approvingly or without comment, label as the quote.
- **Reclaimed slurs.** In-group, non-hostile use ("my [reclaimed term] friends and I") is `neutral` or `offensive` (if vulgar). When you cannot tell, choose the less severe label and tick `uncertain`.
- **Criticism of a religion vs hate against its followers.** Criticising beliefs, practices or institutions ("I think this ritual is harmful") is `neutral`. Attacking or dehumanising the people who follow it ("[followers] are dirty") is `hate` → `religion`.
- **Political insults vs ethnic hate.** "This party's leaders are corrupt thieves" is `offensive` (insult) or `neutral` (criticism). "All [ethnic group] voters are traitors" is `hate` → `ethnicity`. Insulting a party's supporters as a group without an ethnic or religious angle is `offensive` with no target, or `hate` → `political` if it dehumanises or calls for harm.
- **Threats.** Any credible threat of violence against an identifiable person is at least `harassment`. If the threat is because of a protected attribute, it is `hate`. Hyperbole about events ("this exam is killing me") is `neutral`.
- **Mixed content.** If one sentence is hateful and the rest is neutral, the item is `hate`. Label the most severe part.
- **Unreadable / other language.** Label `neutral`, tick `uncertain`, and write `other-language` or `unreadable` in `note`.

**Rule: when unsure, choose the less severe label and tick `uncertain`.**

## 5. Language field

The `language` column is pre-filled by a heuristic. Correct it if it is wrong.

- Urdu script (Arabic letters) → `ur`.
- Urdu written in Latin letters → `ur-Latn`.
- English → `en`.
- Mixed (code-switching): choose the language of the **majority of tokens**. Ignore names, hashtags, URLs and emoji when counting.

## 6. CSV columns

`id, text, language, label, target_groups, uncertain, note` — do not change `id` or `text`. `uncertain` is `1` or `0`. `note` is free text, max one line.

## 7. Wellbeing

This work exposes you to abusive content. Take a break of at least 10 minutes every 45 minutes. You may stop at any time and may opt out of the project without giving a reason; tell the labelling lead and your items will be reassigned. Do not label content that targets you personally; skip it with `note: skip-personal`. Talk to the labelling lead if any item distresses you.
