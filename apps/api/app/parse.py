"""Parse a one-sentence trip request into a validated TripRequest (issue #6)."""

from datetime import date

from anthropic import Anthropic, transform_schema
from anthropic.types import MessageParam, TextBlock
from pydantic import ValidationError

from app.models import TripRequest

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 4000

SYSTEM_PROMPT = """You turn a traveler's one-sentence request into structured trip details.

Today is {today} ({weekday}).

Dates:
- Weeks start on Monday. "this Saturday" or "这周六" is the Saturday of the current
  Monday-to-Sunday week. "next Saturday" or "下周六" is the Saturday of the following week.
- A month and day with no year means the next time that date comes.
- A date range like "Dec 24 to 27" sets start_date to the first day, and days counts
  both ends (4).
- If no date is given, start_date is null.

Budget:
- If no budget is given, budget_amount and budget_currency are null.
- Set budget_currency only when the user names it explicitly: a code (USD, CAD),
  a word (美元, 加币, 人民币), or an unambiguous symbol (€, £).
- A bare "$" leaves budget_currency null, because it could be USD, CAD or AUD.
- Never infer the currency from the city.

Language:
- city and interests are always in English, whatever language the user writes in
  (温哥华 -> "Vancouver", 喜欢自然 -> ["nature"]). interests are short lowercase tags.
- locale is the main language the user wrote in: "zh" or "en".

Never invent details the user didn't give."""


class TripParseError(Exception):
    """Raised when a trip request can't be parsed into a valid TripRequest."""


def build_system_prompt(today: date) -> str:
    return SYSTEM_PROMPT.format(today=today.isoformat(), weekday=today.strftime("%A"))


def parse_trip_request(
    text: str, *, client: Anthropic | None = None, today: date | None = None
) -> TripRequest:
    client = client or Anthropic()
    today = today or date.today()
    system = build_system_prompt(today)
    messages: list[MessageParam] = [{"role": "user", "content": text}]

    for attempt in range(2):
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=messages,
            output_config={
                "format": {"type": "json_schema", "schema": transform_schema(TripRequest)}
            },
        )

        if response.stop_reason == "refusal":
            raise TripParseError("The model declined to parse this request.")

        raw = "".join(block.text for block in response.content if isinstance(block, TextBlock))

        try:
            return TripRequest.model_validate_json(raw)
        except ValidationError as err:
            if attempt == 1:
                raise TripParseError(f"Could not parse the trip request: {err}") from err
            messages = [
                *messages,
                # The API rejects an empty assistant turn, e.g. after a max_tokens cut-off.
                {"role": "assistant", "content": raw or "(empty response)"},
                {
                    "role": "user",
                    "content": f"That JSON failed validation:\n{err}\n"
                    "Return corrected JSON for the original request.",
                },
            ]

    raise AssertionError("unreachable")
