from pydantic import BaseModel, ConfigDict, Field


class UsageDay(BaseModel):
    date: str
    requests: int
    by_endpoint: dict[str, int]
    by_label: dict[str, int]


class UsageResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    key_prefix: str
    from_: str = Field(alias="from")
    to: str
    days: list[UsageDay]
    total: int
