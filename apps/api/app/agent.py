"""A hand-written agent loop: Claude calles the weather tool until it can answer (issue #8)."""

import logging
from datetime import date
from typing import Literal

from anthropic import Anthropic
from anthropic.types import (
    Message,
    MessageParam,
    TextBlock,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlock,
)
from pydantic import BaseModel, ValidationError

from app.cost import calculate_cost_usd
from app.tools.weather import WeatherToolError, get_weather

logger = logging.getLogger(__name__)

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 4000

WEATHER_TOOL: ToolParam = {
    "name": "get_weather",
    "description": (
        "Get the daily weather forecast for a city: high and low temperature in Celsius, "
        "and the chance of rain. Use it whenever an answer depends on the weather. "
        "The forecast covers today and the next 15 days. For an ambiguous city name, "
        "add the region or country after a comma, e.g. 'Vancouver, Washington'."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name in English."},
            "start_date": {"type": "string", "description": "First day, YYYY-MM-DD."},
            "days": {"type": "integer", "description": "Number of days, 1 to 16."},
        },
        "required": ["city", "start_date", "days"],
    },
}

SYSTEM_PROMPT = """You are a travel assistant. Today is {today} ({weekday}).
Use the get_weather tool for anything that depends on the weather. Never guess the forecast.
Answer in the language the user wrote in."""

StopReason = Literal["end_turn", "max_turns", "refusal", "max_tokens", "other"]


class AgentResult(BaseModel):
    answer: str
    stop_reason: StopReason
    turns: int
    input_tokens: int
    output_tokens: int
    cost_usd: float


class WeatherInput(BaseModel):
    """What the model must send to get_weather. Model input is untrusted, so validate it."""

    city: str
    start_date: date
    days: int


def run_agent(question: str, *, client: Anthropic, today: date, max_turns: int = 5) -> AgentResult:
    # ① 新加：调用 API 之前先检查，0 或负数直接报错
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")

    # Built once, before the loop: system and tools must not change between calls.
    system = SYSTEM_PROMPT.format(today=today.isoformat(), weekday=today.strftime("%A"))
    messages: list[MessageParam] = [{"role": "user", "content": question}]
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    answer = ""

    for turn in range(1, max_turns + 1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            tools=[WEATHER_TOOL],
            messages=messages,
        )
        # Price each call on its own: the 100K rate tier applies per request.
        input_tokens += response.usage.input_tokens
        output_tokens += response.usage.output_tokens
        cost_usd += calculate_cost_usd(response.usage.input_tokens, response.usage.output_tokens)
        answer = _text_of(response)

        # ② 替换掉原来的 if response.stop_reason != "tool_use": return ...
        tool_uses = [block for block in response.content if isinstance(block, ToolUseBlock)]
        stop: StopReason | None = None
        if response.stop_reason != "tool_use":
            stop = _stop_reason(response)
        elif not tool_uses:
            stop = "other"  # tool_use with no tool call: never send an empty message
        elif turn == max_turns:
            stop = "max_turns"  # out of turns: don't run tools whose results nobody reads

        if stop is not None:
            return AgentResult(
                answer=answer,
                stop_reason=stop,
                turns=turn,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
            )

        # The whole reply goes back unchanged, thinking blocks included.
        messages.append({"role": "assistant", "content": response.content})
        # ③ 直接用上面算好的 tool_uses
        results = [_run_tool(block) for block in tool_uses]

        # Every tool result goes in ONE user message.
        messages.append({"role": "user", "content": results})

    # ④ 替换掉原来循环后面的 return AgentResult(...)
    raise AssertionError("unreachable: the last turn always returns")


def _text_of(response: Message) -> str:
    return "\n".join(block.text for block in response.content if isinstance(block, TextBlock))


def _stop_reason(response: Message) -> StopReason:
    if response.stop_reason in ("end_turn", "refusal", "max_tokens"):
        return response.stop_reason
    return "other"


def _run_tool(block: ToolUseBlock) -> ToolResultBlockParam:
    try:
        if block.name != "get_weather":
            raise WeatherToolError(f"Unknown tool: {block.name}")
        args = WeatherInput.model_validate(block.input)
        report = get_weather(args.city, args.start_date, args.days)
    except (WeatherToolError, ValidationError) as err:
        logger.info("tool %s input=%s -> error: %s", block.name, block.input, err)
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": str(err),
            "is_error": True,
        }

    rain = ", ".join(f"{day.date}: {day.rain_prob}%" for day in report.days)
    logger.info(
        "tool %s input=%s -> %s, %s: rain %s",
        block.name,
        block.input,
        report.city,
        report.country,
        rain,
    )
    return {"type": "tool_result", "tool_use_id": block.id, "content": report.model_dump_json()}
