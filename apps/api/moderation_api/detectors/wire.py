"""JSON wire format between the API (HttpDetector) and detector_server."""

import base64
import binascii

from pydantic import BaseModel

from moderation_api.detectors.base import DetectorInput
from moderation_api.detectors.image_utils import InvalidImage


class WireInput(BaseModel):
    image_base64: str | None = None
    caption: str | None = None
    language: str | None = None
    text: str | None = None
    normalized_text: str | None = None


def encode_input(inp: DetectorInput) -> dict:
    return WireInput(
        image_base64=base64.b64encode(inp.image).decode() if inp.image is not None else None,
        caption=inp.caption,
        language=inp.language,
        text=inp.text,
        normalized_text=inp.normalized_text,
    ).model_dump()


def decode_input(body: WireInput) -> DetectorInput:
    image = None
    if body.image_base64 is not None:
        try:
            image = base64.b64decode(body.image_base64, validate=True)
        except (binascii.Error, ValueError):
            raise InvalidImage("image_base64 is not valid base64") from None
    return DetectorInput(
        image=image,
        caption=body.caption,
        language=body.language,
        text=body.text,
        normalized_text=body.normalized_text,
    )
