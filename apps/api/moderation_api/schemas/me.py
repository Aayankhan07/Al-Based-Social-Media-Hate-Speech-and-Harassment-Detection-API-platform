from typing import Literal

from pydantic import BaseModel


class MeOut(BaseModel):
    id: str
    email: str
    role: Literal["developer", "reviewer", "admin"]
