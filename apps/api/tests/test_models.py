"""Validation rules of TripRequest (issue #6)."""

from datetime import date
from typing import Any

import pytest
from anthropic import transform_schema
from pydantic import ValidationError

from app.models import TripRequest


def trip_fields(**overrides: Any) -> dict[str, Any]:
    """A valid set of TripRequest fields, with the defaulted ones left out."""
    fields: dict[str, Any] = {
        "city": "Vancouver",
        "start_date": None,
        "days": 3,
        "budget_amount": None,
        "budget_currency": None,
        "interests": ["nature"],
        "locale": "en",
    }
    fields.update(overrides)
    return fields


def test_defaults() -> None:
    trip = TripRequest(**trip_fields())
    assert trip.travelers == 1
    assert trip.pace == "normal"


def test_optional_fields_accept_none() -> None:
    trip = TripRequest(**trip_fields())
    assert trip.start_date is None
    assert trip.budget_amount is None
    assert trip.budget_currency is None


def test_full_request_from_json() -> None:
    trip = TripRequest.model_validate_json(
        '{"city": "Lisbon", "start_date": "2027-01-02", "days": 4, "budget_amount": 1500,'
        ' "budget_currency": "EUR", "travelers": 2, "interests": ["museums", "seafood"],'
        ' "pace": "relaxed", "locale": "zh"}'
    )
    assert trip.start_date == date(2027, 1, 2)
    assert trip.budget_amount == 1500
    assert trip.budget_currency == "EUR"
    assert trip.travelers == 2
    assert trip.pace == "relaxed"
    assert trip.locale == "zh"


def test_city_is_required() -> None:
    fields = trip_fields()
    del fields["city"]
    with pytest.raises(ValidationError):
        TripRequest(**fields)


def test_travelers_must_be_at_least_one() -> None:
    assert TripRequest(**trip_fields(travelers=1)).travelers == 1
    with pytest.raises(ValidationError):
        TripRequest(**trip_fields(travelers=0))


@pytest.mark.parametrize("days", [1, 7, 14])
def test_days_in_range(days: int) -> None:
    assert TripRequest(**trip_fields(days=days)).days == days


@pytest.mark.parametrize("days", [0, 15, -1])
def test_days_out_of_range(days: int) -> None:
    with pytest.raises(ValidationError):
        TripRequest(**trip_fields(days=days))


@pytest.mark.parametrize("pace", ["relaxed", "normal", "packed"])
def test_valid_pace(pace: str) -> None:
    assert TripRequest(**trip_fields(pace=pace)).pace == pace


def test_invalid_pace() -> None:
    with pytest.raises(ValidationError):
        TripRequest(**trip_fields(pace="fast"))


@pytest.mark.parametrize("locale", ["zh", "en"])
def test_valid_locale(locale: str) -> None:
    assert TripRequest(**trip_fields(locale=locale)).locale == locale


def test_invalid_locale() -> None:
    with pytest.raises(ValidationError):
        TripRequest(**trip_fields(locale="fr"))


@pytest.mark.parametrize("currency", ["USD", "CAD", "CNY", "EUR"])
def test_valid_currency(currency: str) -> None:
    assert TripRequest(**trip_fields(budget_currency=currency)).budget_currency == currency


@pytest.mark.parametrize("currency", ["usd", "Usd", "US", "USDT", "$", "", "U$D"])
def test_invalid_currency(currency: str) -> None:
    with pytest.raises(ValidationError):
        TripRequest(**trip_fields(budget_currency=currency))


def test_schema_works_with_structured_output() -> None:
    # transform_schema raises if the model uses a type the API's JSON schema can't express.
    schema = transform_schema(TripRequest)
    assert set(schema["properties"]) == {
        "city",
        "start_date",
        "days",
        "budget_amount",
        "budget_currency",
        "travelers",
        "interests",
        "pace",
        "locale",
    }
