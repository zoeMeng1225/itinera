"""Run 10 sample trip requests through parse_trip_request live and check the results.

Uses a fixed "today" (Tue 2026-12-22) so the expected relative dates stay stable.
Prints each input and what it parsed to, flags rule breaks, and totals the cost of every
API call, retries included. Exits non-zero if any sample fails.

Run from apps/api:  uv run python -m scripts.parse_samples
"""

import os
import sys
from dataclasses import dataclass, field
from datetime import date
from typing import Any, cast

import anthropic
from anthropic.types import Message

from app.cost import calculate_cost_usd
from app.models import TripRequest
from app.parse import TripParseError, parse_trip_request

TODAY = date(2026, 12, 22)  # a Tuesday: this Saturday = 12-26, next Saturday = 2027-01-02


@dataclass
class Sample:
    label: str
    text: str
    expected: dict[str, object] = field(default_factory=dict)


SAMPLES = [
    Sample(
        "zh",
        "下周六去温哥华玩3天，两个人，预算5000加币，喜欢自然和美食",
        {
            "city": "Vancouver",
            "start_date": date(2027, 1, 2),
            "days": 3,
            "travelers": 2,
            "budget_amount": 5000,
            "budget_currency": "CAD",
            "locale": "zh",
        },
    ),
    Sample(
        "zh",
        "想去东京玩一周，节奏轻松点，喜欢动漫和购物",
        {
            "city": "Tokyo",
            "days": 7,
            "pace": "relaxed",
            "start_date": None,
            "budget_amount": None,
            "budget_currency": None,
            "locale": "zh",
        },
    ),
    Sample(
        "en",
        "This Saturday, 4 days in Lisbon for me and my partner, budget €1500, "
        "love museums and seafood",
        {
            "city": "Lisbon",
            "start_date": date(2026, 12, 26),
            "days": 4,
            "travelers": 2,
            "budget_amount": 1500,
            "budget_currency": "EUR",
            "locale": "en",
        },
    ),
    Sample(
        "en",
        "Packed 5-day trip to London, budget £2000, into history and theatre",
        {"city": "London", "days": 5, "pace": "packed", "budget_currency": "GBP", "locale": "en"},
    ),
    Sample(
        "mixed",
        "去 Seattle 3 days, budget 800 USD, 喜欢 coffee 和 hiking",
        {"city": "Seattle", "days": 3, "budget_amount": 800, "budget_currency": "USD"},
    ),
    Sample(
        "mixed",
        "Planning a 上海 trip, 2 days, 喜欢美食, relaxed pace please",
        {"city": "Shanghai", "days": 2, "pace": "relaxed"},
    ),
    Sample(
        "missing info",
        "Paris, 3 days",
        {
            "city": "Paris",
            "days": 3,
            "start_date": None,
            "budget_amount": None,
            "budget_currency": None,
            "locale": "en",
        },
    ),
    Sample(
        "missing info (bare $)",
        "4 days in Vancouver, budget $600, like hiking",
        {"city": "Vancouver", "days": 4, "budget_amount": 600, "budget_currency": None},
    ),
    Sample(
        "typos",
        "3 dayz in Barcalona, lov architechture and tapas, budjet 1000 euros",
        {"city": "Barcelona", "days": 3, "budget_amount": 1000, "budget_currency": "EUR"},
    ),
    Sample(
        "typos (zh)",
        "去京都玩两填，喜欢寺庙",
        {"city": "Kyoto", "days": 2, "locale": "zh"},
    ),
]


class UsageTrackingMessages:
    """Wraps client.messages and adds up tokens and cost of every call."""

    def __init__(self, messages: Any) -> None:
        self._messages = messages
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0

    def create(self, **kwargs: Any) -> Message:
        response = self._messages.create(**kwargs)
        assert isinstance(response, Message)
        self.calls += 1
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        # Cost per call: the long-prompt rate depends on each call's own input size.
        self.cost_usd += calculate_cost_usd(
            response.usage.input_tokens, response.usage.output_tokens
        )
        return response


class UsageTrackingClient:
    def __init__(self, client: anthropic.Anthropic) -> None:
        self.messages = UsageTrackingMessages(client.messages)


def rule_breaks(sample: Sample, trip: TripRequest) -> list[str]:
    problems = []
    if not trip.city.isascii():
        problems.append(f"city is not English: {trip.city!r}")
    for interest in trip.interests:
        if not interest.isascii() or interest != interest.lower():
            problems.append(f"interest is not a lowercase English tag: {interest!r}")
    for name, expected in sample.expected.items():
        actual = getattr(trip, name)
        if actual != expected:
            problems.append(f"{name}: expected {expected!r}, got {actual!r}")
    return problems


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Add it to .env at the repo root.")

    tracker = UsageTrackingClient(anthropic.Anthropic())
    client = cast(anthropic.Anthropic, tracker)
    failures = 0

    for number, sample in enumerate(SAMPLES, start=1):
        print(f"### {number}. {sample.label}")
        print(f"Input: {sample.text}")
        try:
            trip = parse_trip_request(sample.text, client=client, today=TODAY)
        except TripParseError as error:
            failures += 1
            print(f"FAILED to parse: {error}\n")
            continue

        print(f"Parsed: {trip.model_dump_json()}")
        problems = rule_breaks(sample, trip)
        if problems:
            failures += 1
            for problem in problems:
                print(f"  RULE BREAK: {problem}")
        print()

    usage = tracker.messages
    print(f"Samples: {len(SAMPLES)}, failed or with rule breaks: {failures}")
    print(f"API calls: {usage.calls} (retries included)")
    print(f"Input tokens:  {usage.input_tokens}")
    print(f"Output tokens: {usage.output_tokens}")
    print(f"Total cost: ${usage.cost_usd:.4f}")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
