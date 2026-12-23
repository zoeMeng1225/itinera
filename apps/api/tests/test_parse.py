"""parse_trip_request with a fake Anthropic client: no API calls, no key needed (issue #6)."""

import copy
from datetime import date
from typing import Any, cast

import pytest
from anthropic import Anthropic, transform_schema
from anthropic.types import Message, StopReason, TextBlock, Usage
from pydantic import ValidationError

from app.models import TripRequest
from app.parse import TripParseError, parse_trip_request

TODAY = date(2026, 12, 22)  # a Tuesday
REQUEST = "This Saturday, 3 days in Vancouver for two, relaxed, love nature and food"

VALID_JSON = (
    '{"city": "Vancouver", "start_date": "2026-12-26", "days": 3, "budget_amount": null,'
    ' "budget_currency": null, "travelers": 2, "interests": ["nature", "food"],'
    ' "pace": "relaxed", "locale": "en"}'
)
TOO_MANY_DAYS_JSON = VALID_JSON.replace('"days": 3', '"days": 21')
LOWERCASE_CURRENCY_JSON = VALID_JSON.replace('"budget_currency": null', '"budget_currency": "usd"')
TRUNCATED_JSON = '{"city": "Vancouver", "start_da'


def make_message(text: str, stop_reason: StopReason = "end_turn") -> Message:
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model="claude-haiku-5-5",
        content=[TextBlock(type="text", text=text)] if text else [],
        stop_reason=stop_reason,
        usage=Usage(input_tokens=100, output_tokens=50),
    )


class FakeMessages:
    """Stands in for client.messages: returns queued replies and records each call."""

    def __init__(self, replies: list[Message]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Message:
        # Deep copy, so a messages list the caller appends to later doesn't change this record.
        self.calls.append(copy.deepcopy(kwargs))
        if not self._replies:
            raise AssertionError("parse_trip_request made more API calls than the test expected")
        return self._replies.pop(0)


class FakeClient:
    def __init__(self, replies: list[Message]) -> None:
        self.messages = FakeMessages(replies)


def run(fake: FakeClient, text: str = REQUEST) -> TripRequest:
    return parse_trip_request(text, client=cast(Anthropic, fake), today=TODAY)


# --- first reply valid ---


def test_valid_reply_makes_one_call() -> None:
    fake = FakeClient([make_message(VALID_JSON)])
    assert run(fake) == TripRequest.model_validate_json(VALID_JSON)
    assert len(fake.messages.calls) == 1


def test_call_arguments() -> None:
    fake = FakeClient([make_message(VALID_JSON)])
    run(fake)
    call = fake.messages.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["max_tokens"] == 4000
    assert call["messages"] == [{"role": "user", "content": REQUEST}]
    assert call["output_config"]["format"] == {
        "type": "json_schema",
        "schema": transform_schema(TripRequest),
    }


def test_system_prompt_has_today_and_weekday() -> None:
    fake = FakeClient([make_message(VALID_JSON)])
    run(fake)
    system = fake.messages.calls[0]["system"]
    assert isinstance(system, str)
    assert "2026-12-22" in system
    assert "Tuesday" in system


def test_today_is_injected_not_read_from_clock() -> None:
    fake = FakeClient([make_message(VALID_JSON)])
    parse_trip_request(REQUEST, client=cast(Anthropic, fake), today=date(2027, 3, 1))
    system = fake.messages.calls[0]["system"]
    assert "2027-03-01" in system
    assert "Monday" in system


# --- retry ---


@pytest.mark.parametrize(
    ("bad_json", "field"),
    [(TOO_MANY_DAYS_JSON, "days"), (LOWERCASE_CURRENCY_JSON, "budget_currency")],
)
def test_validation_error_is_sent_back_once(bad_json: str, field: str) -> None:
    fake = FakeClient([make_message(bad_json), make_message(VALID_JSON)])
    assert run(fake) == TripRequest.model_validate_json(VALID_JSON)

    calls = fake.messages.calls
    assert len(calls) == 2
    retry_messages = calls[1]["messages"]
    assert len(retry_messages) == 3
    assert retry_messages[0] == {"role": "user", "content": REQUEST}
    assert retry_messages[1] == {"role": "assistant", "content": bad_json}
    assert retry_messages[2]["role"] == "user"
    assert isinstance(retry_messages[2]["content"], str)
    assert field in retry_messages[2]["content"]


def test_retry_keeps_system_prompt_and_schema() -> None:
    fake = FakeClient([make_message(TOO_MANY_DAYS_JSON), make_message(VALID_JSON)])
    run(fake)
    first, second = fake.messages.calls
    assert second["system"] == first["system"]
    assert second["output_config"] == first["output_config"]
    assert second["model"] == first["model"]
    assert second["max_tokens"] == first["max_tokens"]


def test_invalid_json_is_retried() -> None:
    fake = FakeClient([make_message(TRUNCATED_JSON), make_message(VALID_JSON)])
    assert run(fake) == TripRequest.model_validate_json(VALID_JSON)
    assert len(fake.messages.calls) == 2


def test_max_tokens_cutoff_is_retried() -> None:
    fake = FakeClient(
        [make_message(TRUNCATED_JSON, stop_reason="max_tokens"), make_message(VALID_JSON)]
    )
    assert run(fake) == TripRequest.model_validate_json(VALID_JSON)
    assert len(fake.messages.calls) == 2


def test_two_failures_raise_after_two_calls() -> None:
    fake = FakeClient([make_message(TOO_MANY_DAYS_JSON), make_message(TOO_MANY_DAYS_JSON)])
    with pytest.raises(TripParseError) as excinfo:
        run(fake)
    assert len(fake.messages.calls) == 2
    assert isinstance(excinfo.value.__cause__, ValidationError)


def test_two_cutoffs_raise() -> None:
    fake = FakeClient(
        [
            make_message(TRUNCATED_JSON, stop_reason="max_tokens"),
            make_message(TRUNCATED_JSON, stop_reason="max_tokens"),
        ]
    )
    with pytest.raises(TripParseError):
        run(fake)
    assert len(fake.messages.calls) == 2


# --- refusal ---


def test_refusal_raises_without_retry() -> None:
    fake = FakeClient([make_message("", stop_reason="refusal")])
    with pytest.raises(TripParseError):
        run(fake)
    assert len(fake.messages.calls) == 1
