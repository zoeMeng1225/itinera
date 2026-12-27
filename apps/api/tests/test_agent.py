"""Spec for run_agent: the hand-written tool loop, with a fake Claude client (issue #8).

No API or network calls: Claude is FakeClient, and app.agent.get_weather is replaced by a
recording fake, so the loop is tested without touching Open-Meteo.

The contract these tests pin down, for app/agent.py:

- run_agent(question, *, client, today, max_turns) -> AgentResult
- AgentResult: answer, stop_reason, turns, input_tokens, output_tokens, cost_usd
  stop_reason is "end_turn" | "max_turns" | "refusal" | "max_tokens" | "other"
- WEATHER_TOOL: the tool definition sent as tools=[WEATHER_TOOL]
- The tool input is {"city": str, "start_date": "YYYY-MM-DD", "days": int}
- A successful tool result's content is the WeatherReport as a JSON string
- Steps are logged on the "app.agent" logger at INFO
"""

import json
import logging
from datetime import date
from typing import Any, cast

import pytest
from anthropic import Anthropic
from anthropic.types import ContentBlock, Message, StopReason

from app.agent import WEATHER_TOOL, AgentResult, run_agent
from app.cost import calculate_cost_usd
from app.tools.weather import DayWeather, WeatherReport, WeatherToolError
from tests.fakes import (
    FakeClient,
    make_message,
    text_block,
    text_message,
    thinking_block,
    tool_use,
)

TODAY = date(2026, 12, 24)  # a Thursday: "this Saturday" is 2026-12-26
QUESTION = "温哥华这周六适合爬山吗？"
SATURDAY_INPUT: dict[str, object] = {"city": "Vancouver", "start_date": "2026-12-26", "days": 1}

REPORT = WeatherReport(
    city="Vancouver",
    region="British Columbia",
    country="Canada",
    timezone="America/Vancouver",
    days=[DayWeather(date=date(2026, 12, 26), high_c=6.0, low_c=2.1, rain_prob=97)],
)


class FakeWeather:
    """Stands in for app.agent.get_weather: records each call, then returns or raises."""

    def __init__(self, result: WeatherReport | Exception = REPORT) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def __call__(self, city: str, start_date: date, days: int, **kwargs: Any) -> WeatherReport:
        self.calls.append({"city": city, "start_date": start_date, "days": days})
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def weather(monkeypatch: pytest.MonkeyPatch) -> FakeWeather:
    fake = FakeWeather()
    monkeypatch.setattr("app.agent.get_weather", fake)
    return fake


def tool_message(
    *blocks: ContentBlock,
    stop_reason: StopReason = "tool_use",
    input_tokens: int = 100,
    output_tokens: int = 50,
) -> Message:
    return make_message(
        list(blocks),
        stop_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def run(fake: FakeClient, max_turns: int = 5) -> AgentResult:
    return run_agent(QUESTION, client=cast(Anthropic, fake), today=TODAY, max_turns=max_turns)


def tool_results(call: dict[str, Any]) -> list[dict[str, Any]]:
    """The tool_result blocks in the last (user) message of a recorded create() call."""
    last = call["messages"][-1]
    assert last["role"] == "user"
    content = list(last["content"])
    assert all(block["type"] == "tool_result" for block in content)
    return content


# --- the four cases the issue requires ---


def test_answer_without_tools(weather: FakeWeather) -> None:
    fake = FakeClient([text_message("周六会下雨，不太适合爬山。")])
    result = run(fake)

    assert result.answer == "周六会下雨，不太适合爬山。"
    assert result.stop_reason == "end_turn"
    assert result.turns == 1
    assert len(fake.messages.calls) == 1
    assert weather.calls == []
    assert fake.messages.calls[0]["messages"] == [{"role": "user", "content": QUESTION}]


def test_one_tool_call(weather: FakeWeather) -> None:
    first = tool_message(thinking_block(), tool_use("toolu_1", "get_weather", SATURDAY_INPUT))
    fake = FakeClient([first, text_message("Rain is likely (97%), so pick another day.")])
    result = run(fake)

    assert result.answer == "Rain is likely (97%), so pick another day."
    assert result.stop_reason == "end_turn"
    assert result.turns == 2

    # The tool ran with parsed arguments: start_date is a date, not a string.
    assert weather.calls == [{"city": "Vancouver", "start_date": date(2026, 12, 26), "days": 1}]

    # Exactly two messages were appended: the assistant turn as-is, then one user turn.
    messages = fake.messages.calls[1]["messages"]
    assert len(messages) == 3
    assert messages[0] == {"role": "user", "content": QUESTION}
    assert messages[1] == {"role": "assistant", "content": first.content}
    assert messages[2]["role"] == "user"

    [result_block] = tool_results(fake.messages.calls[1])
    assert result_block["tool_use_id"] == "toolu_1"
    assert result_block.get("is_error", False) is False
    assert json.loads(result_block["content"]) == REPORT.model_dump(mode="json")


def test_tool_error_goes_back_to_the_model(weather: FakeWeather) -> None:
    weather.result = WeatherToolError("No place found for 'Atlantis'.")
    bad_city = {"city": "Atlantis", "start_date": "2026-12-26", "days": 1}
    fake = FakeClient(
        [
            tool_message(tool_use("toolu_1", "get_weather", bad_city)),
            text_message("I couldn't find Atlantis. Which city did you mean?"),
        ]
    )
    result = run(fake)  # must not raise

    [result_block] = tool_results(fake.messages.calls[1])
    assert result_block["tool_use_id"] == "toolu_1"
    assert result_block["is_error"] is True
    assert "No place found for 'Atlantis'." in result_block["content"]
    assert result.stop_reason == "end_turn"
    assert result.answer == "I couldn't find Atlantis. Which city did you mean?"


def test_max_turns_returns_result_with_totals(weather: FakeWeather) -> None:
    fake = FakeClient(
        [
            tool_message(
                text_block("Checking."),
                tool_use("toolu_1", "get_weather", SATURDAY_INPUT),
                input_tokens=1_000,
                output_tokens=200,
            ),
            tool_message(
                text_block("Checking again."),
                tool_use("toolu_2", "get_weather", SATURDAY_INPUT),
                input_tokens=1_500,
                output_tokens=300,
            ),
            # A third reply that must never be requested: FakeClient raises if it is.
        ]
    )
    result = run(fake, max_turns=2)

    assert len(fake.messages.calls) == 2
    assert result.stop_reason == "max_turns"
    assert result.turns == 2
    assert result.answer == "Checking again."
    assert result.input_tokens == 2_500
    assert result.output_tokens == 500
    assert result.cost_usd == pytest.approx(
        calculate_cost_usd(1_000, 200) + calculate_cost_usd(1_500, 300)
    )


def test_last_turn_tools_are_not_run(weather: FakeWeather) -> None:
    # On the last allowed turn there is no next call to send results in, so running the
    # tool would only waste an Open-Meteo request and log a result the model never sees.
    fake = FakeClient(
        [
            tool_message(tool_use("toolu_1", "get_weather", SATURDAY_INPUT)),
            tool_message(tool_use("toolu_2", "get_weather", SATURDAY_INPUT)),
        ]
    )
    result = run(fake, max_turns=2)

    assert len(weather.calls) == 1
    assert result.stop_reason == "max_turns"
    assert result.turns == 2


def test_tool_use_stop_without_tool_calls_returns_other(weather: FakeWeather) -> None:
    # A follow-up request with an empty user message would be rejected with a 400, so stop.
    fake = FakeClient([tool_message(text_block("Let me check."), stop_reason="tool_use")])
    result = run(fake)

    assert result.stop_reason == "other"
    assert result.turns == 1
    assert result.answer == "Let me check."
    assert len(fake.messages.calls) == 1
    assert weather.calls == []


@pytest.mark.parametrize("max_turns", [0, -1])
def test_max_turns_below_one_raises(weather: FakeWeather, max_turns: int) -> None:
    fake = FakeClient([])
    with pytest.raises(ValueError):
        run(fake, max_turns=max_turns)
    assert fake.messages.calls == []


# --- token and cost totals ---


def test_cost_is_priced_per_call_not_on_summed_tokens(weather: FakeWeather) -> None:
    # One call above the 100K long-prompt threshold, one below. Pricing the summed tokens
    # would put both on the long-prompt rate and give a different total.
    fake = FakeClient(
        [
            tool_message(
                tool_use("toolu_1", "get_weather", SATURDAY_INPUT),
                input_tokens=150_000,
                output_tokens=200,
            ),
            make_message([text_block("Done.")], "end_turn", input_tokens=1_000, output_tokens=300),
        ]
    )
    result = run(fake)

    per_call = calculate_cost_usd(150_000, 200) + calculate_cost_usd(1_000, 300)
    summed = calculate_cost_usd(151_000, 500)
    assert per_call != pytest.approx(summed)
    assert result.cost_usd == pytest.approx(per_call)
    assert result.input_tokens == 151_000
    assert result.output_tokens == 500


# --- message flow details (sections 1 and 2 of the plan) ---


def test_thinking_block_is_passed_back_unchanged_and_first(weather: FakeWeather) -> None:
    thinking = thinking_block(signature="sig_keep_me")
    first = tool_message(thinking, tool_use("toolu_1", "get_weather", SATURDAY_INPUT))
    fake = FakeClient([first, text_message("Done.")])
    run(fake)

    assistant = fake.messages.calls[1]["messages"][1]
    content = list(assistant["content"])
    # Empty thinking text is normal on Haiku 5.5; the block must still be sent back.
    assert content[0] == thinking
    assert content[0].signature == "sig_keep_me"
    assert content == list(first.content)


def test_parallel_tool_calls_get_one_user_message(weather: FakeWeather) -> None:
    sunday = {"city": "Vancouver", "start_date": "2026-12-27", "days": 1}
    fake = FakeClient(
        [
            tool_message(
                tool_use("toolu_sat", "get_weather", SATURDAY_INPUT),
                tool_use("toolu_sun", "get_weather", sunday),
            ),
            text_message("Done."),
        ]
    )
    run(fake)

    messages = fake.messages.calls[1]["messages"]
    assert len(messages) == 3  # both results in one user message, not two
    results = tool_results(fake.messages.calls[1])
    assert [block["tool_use_id"] for block in results] == ["toolu_sat", "toolu_sun"]
    assert len(weather.calls) == 2


def test_unknown_tool_is_an_error_result(weather: FakeWeather) -> None:
    fake = FakeClient(
        [
            tool_message(tool_use("toolu_1", "get_flights", {"to": "Tokyo"})),
            text_message("Sorry, I can only check the weather."),
        ]
    )
    result = run(fake)

    [result_block] = tool_results(fake.messages.calls[1])
    assert result_block["is_error"] is True
    assert "get_flights" in result_block["content"]
    assert weather.calls == []
    assert result.stop_reason == "end_turn"


@pytest.mark.parametrize(
    "bad_input",
    [
        {"start_date": "2026-12-26", "days": 1},  # city missing
        {"city": "Vancouver", "start_date": "this Saturday", "days": 1},  # not a date
        {"city": "Vancouver", "start_date": "2026-12-26"},  # days missing
    ],
    ids=["missing-city", "bad-date", "missing-days"],
)
def test_invalid_tool_input_is_an_error_result(
    weather: FakeWeather, bad_input: dict[str, object]
) -> None:
    fake = FakeClient(
        [
            tool_message(tool_use("toolu_1", "get_weather", bad_input)),
            text_message("Let me try that again."),
        ]
    )
    run(fake)  # must not raise

    [result_block] = tool_results(fake.messages.calls[1])
    assert result_block["is_error"] is True
    assert weather.calls == []


# --- other stops: no tool runs (section 3 of the plan) ---


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [("refusal", "refusal"), ("max_tokens", "max_tokens"), ("stop_sequence", "other")],
)
def test_other_stops_return_without_running_tools(
    weather: FakeWeather, stop_reason: StopReason, expected: str
) -> None:
    # A tool_use block in a refused or cut-off turn must not run: its input may be incomplete.
    fake = FakeClient(
        [
            tool_message(
                text_block("Partial"),
                tool_use("toolu_1", "get_weather", SATURDAY_INPUT),
                stop_reason=stop_reason,
            )
        ]
    )
    result = run(fake)

    assert result.stop_reason == expected
    assert result.turns == 1
    assert len(fake.messages.calls) == 1
    assert weather.calls == []


# --- request shape ---


def test_model_system_and_tools(weather: FakeWeather) -> None:
    fake = FakeClient([text_message("Done.")])
    run(fake)
    call = fake.messages.calls[0]

    assert call["model"] == "claude-haiku-5-5"
    assert "2026-12-24" in str(call["system"])  # today, so "这周六" can be resolved
    assert call["tools"] == [WEATHER_TOOL]


def test_weather_tool_definition() -> None:
    assert WEATHER_TOOL["name"] == "get_weather"
    assert WEATHER_TOOL.get("description")
    schema = cast(dict[str, Any], WEATHER_TOOL["input_schema"])
    assert schema["type"] == "object"
    assert {"city", "start_date", "days"} <= set(schema["properties"])
    assert {"city", "start_date", "days"} <= set(schema["required"])


def test_system_and_tools_never_change_between_calls(weather: FakeWeather) -> None:
    # Haiku 5.5 thinking blocks stay valid only while everything before them is unchanged.
    fake = FakeClient(
        [
            tool_message(thinking_block(), tool_use("toolu_1", "get_weather", SATURDAY_INPUT)),
            tool_message(thinking_block(), tool_use("toolu_2", "get_weather", SATURDAY_INPUT)),
            text_message("Done."),
        ]
    )
    run(fake)
    first, second, third = fake.messages.calls

    assert first["system"] == second["system"] == third["system"]
    assert first["tools"] == second["tools"] == third["tools"]
    assert first["model"] == second["model"] == third["model"]
    # Append-only: each request's messages start with the previous request's messages.
    assert second["messages"][:1] == first["messages"]
    assert third["messages"][:3] == second["messages"]


# --- logging ---


def test_logs_tool_name_input_and_short_result(
    weather: FakeWeather, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="app.agent")
    fake = FakeClient(
        [
            tool_message(tool_use("toolu_1", "get_weather", SATURDAY_INPUT)),
            text_message("Done."),
        ]
    )
    run(fake)

    log = caplog.text
    assert "get_weather" in log
    assert "Vancouver" in log
    assert "2026-12-26" in log
    assert "97" in log  # the rain probability, from the short result


def test_logs_tool_errors(weather: FakeWeather, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="app.agent")
    weather.result = WeatherToolError("No place found for 'Atlantis'.")
    fake = FakeClient(
        [
            tool_message(tool_use("toolu_1", "get_weather", SATURDAY_INPUT)),
            text_message("Done."),
        ]
    )
    run(fake)

    assert "No place found for 'Atlantis'." in caplog.text
