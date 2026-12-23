"""Data models shared by the parser and, later, the agents."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class TripRequest(BaseModel):
    """A user's trip request, parsed into fields the rest of the pipeline can use."""

    city: str
    start_date: date | None = None
    days: int = Field(ge=1, le=14)
    budget_amount: float | None = None
    budget_currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    travelers: int = Field(default=1, ge=1)
    interests: list[str]
    pace: Literal["relaxed", "normal", "packed"] = "normal"
    locale: Literal["zh", "en"]
