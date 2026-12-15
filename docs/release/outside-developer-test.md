# Outside-developer integration test (Phase 7 exit criterion)

Goal (spec 14): "An outside developer integrates from the docs alone in under 30 minutes (timed)."

Status: **pending** (not yet run with a participant). The result goes in the timing sheet below.

## Participant

A developer who has not worked on this project and has not seen the code. Record their background in one line (e.g. "backend developer, Python, 3 years"), not their name, unless they agree to be named.

## Material given

Only: the link to `docs/quickstart.md` (with the "Before you start" box filled in) and the console URL. No verbal help; answer only "it's in the docs" or stop the clock if they are blocked (record where).

## Task

Write a small program, in a language of their choice, that:

1. reads these five lines from a file (one text per line):
   - `What a lovely video, thanks for sharing!`
   - `you are such an idiot`
   - `bohat acha video hai`
   - `tum pagal ho`
   - `یہ ویڈیو بہت اچھی ہے`
2. sends each to `POST /v1/moderate/text`,
3. prints `language_detected`, `decision.label` and `decision.recommended_action` for each,
4. waits and retries when it gets `429`,
5. sends one `POST /v1/feedback` for a label they disagree with.

The observer does not judge the labels as right or wrong for the timing; the test is whether the integration works. `language_detected` is the detector's guess (it can differ from what a person expects for a short Roman Urdu line); a participant must not lose time on that.

## Timing sheet

| step | started (hh:mm) | finished (hh:mm) | blocked? where |
| --- | --- | --- | --- |
| opened the quickstart | | | |
| account and key created | | | |
| first successful request | | | |
| all five texts printed | | | |
| 429 handling written | | | |
| feedback sent | | | |

Total minutes: ____ (pass: < 30). Observer: ____. Date: ____.

Notes for the observer: the key is created in the console (sign in with Google or an email link), so allow for the email to arrive; the clock includes it. Each key allows 60 requests per minute, so a normal run does not reach a `429`; to see the retry path work, the participant may send the five texts in a loop. If the deployment's per-address limit is on and several people test from one network, they share it.

## Debrief (5 minutes, after the clock stops)

- What was unclear or missing in the docs?
- What did you expect the API to do differently?

Every doc problem found becomes an edit to `docs/quickstart.md` in the same week; record the commit here.
