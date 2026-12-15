# 04 — Detector interface

Every model (text, image, thread, language id) is a plug-in behind this interface. The API never imports a concrete detector; it asks the registry.

File: `apps/api/moderation_api/detectors/base.py`

```python
from typing import Literal, Protocol
from pydantic import BaseModel, Field

Label = Literal["hate", "offensive", "harassment", "neutral"]
LABELS: tuple[Label, ...] = ("hate", "offensive", "harassment", "neutral")

TargetGroup = Literal[
    "religion", "ethnicity", "nationality", "gender", "sexual_orientation",
    "disability", "caste", "political", "other",
]

class Span(BaseModel):
    start: int
    end: int
    text: str
    weight: float = Field(ge=0.0, le=1.0)

class Region(BaseModel):
    x: float; y: float; w: float; h: float   # fractions of image size
    weight: float = Field(ge=0.0, le=1.0)

class Explanation(BaseModel):
    method: str                      # "occlusion", "none", "occlusion+gradcam"
    spans: list[Span] = []
    regions: list[Region] = []
    normalized_text: str | None = None

class DetectorInput(BaseModel):
    text: str | None = None          # original text (not normalised)
    normalized_text: str | None = None
    language: str | None = None      # "en" | "ur" | "ur-Latn" | None
    image: bytes | None = None
    caption: str | None = None
    messages: list["ThreadMessage"] | None = None   # thread detector only

class ThreadMessage(BaseModel):
    id: str
    author_id: str
    text: str
    reply_to: str | None = None
    timestamp: str | None = None

class DetectorOutput(BaseModel):
    label: Label
    scores: dict[Label, float]       # all four keys, sum ≈ 1
    target_groups: list[TargetGroup] = []
    explanation: Explanation
    model_version: str
    language: str | None = None
    extra: dict = {}                 # detector-specific (ocr_text, thread stats)

class Detector(Protocol):
    name: str                        # "text" | "image" | "thread" | "langid"
    version: str                     # model_version string

    def load(self) -> None: ...
    def predict(self, inp: DetectorInput) -> DetectorOutput: ...
    def predict_batch(self, inps: list[DetectorInput]) -> list[DetectorOutput]: ...
    def health(self) -> bool: ...
```

<!-- added during Phase 4 --> `DetectorInput.context: dict | None` carries request context to the thread detector (`{"display_names": {name: author_id}}` for @mention resolution). Text and image detectors ignore it.

## Rules

- `load()` is called once at process start by the registry; it must raise if the artifact is missing. `predict()` must never be called before `load()`.
- `predict()` is synchronous and must return within the per-detector timeout (`settings.detector_timeout_s`, default 5; image 15). The API wraps the call in a thread with a timeout and returns `503 detector_unavailable` on expiry.
- `scores` must contain all four labels; the registry validates `abs(sum - 1) < 0.01` and `label == argmax`.
- `explanation.spans` offsets refer to `DetectorInput.text` (the original), not the normalised text. Detectors that work on normalised text must map offsets back (helper in `normalize.py`: `OffsetMap`).
- `predict_batch` default implementation may loop over `predict`; ONNX detectors should batch for real.
- Detectors are stateless between calls; no per-request caching.
- Optional: `explain(inp, out) -> Explanation`. A detector that defers expensive explanations returns `explanation.method == "pending"` from `predict()`; the API then calls `registry.explain(name, inp, out)` after the response is sent and stores the result. Detectors without `explain()` always return their explanation from `predict()`. <!-- added during Phase 1 -->

## Registry

File: `apps/api/moderation_api/detectors/registry.py`

```python
class DetectorRegistry:
    def __init__(self, settings: Settings): ...
    def load_all(self) -> None            # instantiate per settings, call load()
    def get(self, name: str) -> Detector  # KeyError if not configured
    def health(self) -> dict[str, str]    # {"text": "ok", "image": "missing", ...}
```

Configuration (env vars, see `11-infra-devops-observability.md`):

| var | values | default |
| --- | --- | --- |
| `TEXT_DETECTOR` | `stub`, `onnx` | `stub` |
| `TEXT_MODEL_PATH` | path to directory with `model.onnx`, `tokenizer/`, `labels.json`, `version.txt` | `./artifacts/text` |
| `IMAGE_DETECTOR` | `none`, `stub`, `clip` | `none` |
| `IMAGE_DETECTOR_URL` | URL of a detector server | empty |
| `THREAD_DETECTOR` | `none`, `stub`, `v1` | `none` |
| `LANGID_DETECTOR` | `heuristic`, `charngram` | `heuristic` |

<!-- added during Phase 4 --> `THREAD_DETECTOR=stub` and `v1` build the same `ThreadV1Detector` (it has no artifact; with `TEXT_DETECTOR=stub` it is deterministic). Its timeout is `THREAD_DETECTOR_TIMEOUT_S` (default 15 s), because it runs the text detector on up to 200 messages.

<!-- added during Phase 6 --> `HttpDetector` (`detectors/http.py`) implements `Detector` and `explain()` by calling a detector server (`moderation_api/detector_server.py`): `GET /health` → `{status, detector, version, device}`; `POST /v1/predict` with `{image_base64, caption, language, text, normalized_text}` → `DetectorOutput`; `POST /v1/explain` with `{input, output}` → `Explanation`; header `Authorization: Bearer <DETECTOR_SHARED_TOKEN>` when set. The server checks the token (scheme `Bearer` required) before it reads any body (401), and refuses a body over `base64(MAX_IMAGE_BYTES)` plus 1 MiB by `Content-Length` or by bytes received (413); only `/health` is open. When `IMAGE_DETECTOR_URL` is set it replaces `IMAGE_DETECTOR`. Its `load()` does not fail when the remote is down; `/health` shows `"error"` (one bounded 2 s check per 10 s, shared by concurrent callers) and calls raise `DetectorUnavailable` (→ 503). A remote 415 becomes `InvalidImage` (→ 415); a 200 answer that is not a valid `DetectorOutput`/`Explanation`, fails `validate_output` or has an empty `model_version` (for example an HTML page from a sleeping Space) is also `DetectorUnavailable`. Error details never contain the detector URL or token. With `ENFORCE_ACTIVE_VERSION=true`, a remote detector whose version is still unknown at start (it was down) is left out of the check and a warning is logged; a remote that is up is checked like any other.

`none` means the endpoint returns `503 detector_unavailable` and `/health` reports `"missing"` without failing overall unless `REQUIRE_DETECTORS` lists it.

## Stub detector (Phase 0)

`stub.py` — deterministic, no ML, used in tests and local development:

- Lower-cases the text; if it contains any word from a small built-in list of English slurs placeholder tokens (`["stubhate"]`) → `hate` 0.9; `["stubharass"]` → `harassment` 0.9; `["stuboffend"]` → `offensive` 0.9; else `neutral` 0.97.
- Explanation: a single span over the matched word, weight 1.0, method `"stub"`.
- `version = "text-stub-0.0.1"`.

## Model artifact layout (text, ONNX)

```
artifacts/text/
  model.onnx            int8-quantised
  model.fp32.onnx       fp32 graph kept for the quantisation check and fallback (TEXT_MODEL_FILE)
  model.onnx.data       fp32 weights stored as ONNX external data; ship it with the directory <!-- added during Phase 1 -->
  tokenizer/            HF tokenizer files
  labels.json           ["hate","offensive","harassment","neutral"]
  targets.json          target group head labels (Phase 1b)
  version.txt           text-xlmr-2026.12.05-a3f1
  metrics.json          output of ml/eval/evaluate.py
```

The registry reads `version.txt` and refuses to start if it does not match `model_versions.active` in the database when `ENFORCE_ACTIVE_VERSION=true` (Phase 3).
