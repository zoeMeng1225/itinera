"""get_weather against recorded Open-Meteo responses: no network calls (issue #8)."""

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest

from app.tools.weather import (
    DayWeather,
    WeatherToolError,
    get_weather,
    make_http_client,
)

FIXTURES = Path(__file__).parent / "fixtures" / "open_meteo"
GEOCODING = ("geocoding-api.open-meteo.com", "/v1/search")
FORECAST = ("api.open-meteo.com", "/v1/forecast")

Handler = Callable[[httpx2.Request], httpx2.Response]


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text())


class FakeOpenMeteo:
    """A MockTransport that serves one response per endpoint and records every request."""

    def __init__(self, routes: dict[tuple[str, str], Handler]) -> None:
        self.routes = routes
        self.requests: list[httpx2.Request] = []
        self.client = httpx2.Client(transport=httpx2.MockTransport(self._handle))

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        key = (request.url.host, request.url.path)
        if key not in self.routes:
            raise AssertionError(f"Unexpected request: {request.url}")
        return self.routes[key](request)

    def params(self, route: tuple[str, str]) -> dict[str, str]:
        matching = [r for r in self.requests if (r.url.host, r.url.path) == route]
        assert len(matching) == 1, f"expected one request to {route}, got {len(matching)}"
        return dict(matching[0].url.params)


def respond(status: int, body: Any) -> Handler:
    return lambda request: httpx2.Response(status, json=body)


def vancouver_routes() -> dict[tuple[str, str], Handler]:
    return {
        GEOCODING: respond(200, fixture("geocode_vancouver.json")),
        FORECAST: respond(200, fixture("forecast_vancouver.json")),
    }


# --- geocoding ---


def test_picks_vancouver_bc_not_wa_or_the_island() -> None:
    # The recorded results hold Vancouver BC (pop. 662k), Vancouver WA (196k) and
    # Vancouver Island (749k). An exact name match wins first, then population.
    api = FakeOpenMeteo(vancouver_routes())
    report = get_weather("Vancouver", date(2026, 12, 24), 4, http=api.client)
    assert report.city == "Vancouver"
    assert report.region == "British Columbia"
    assert report.country == "Canada"
    assert report.timezone == "America/Vancouver"


def test_geocoding_request_params() -> None:
    api = FakeOpenMeteo(vancouver_routes())
    get_weather("Vancouver", date(2026, 12, 24), 4, http=api.client)
    params = api.params(GEOCODING)
    assert params["name"] == "Vancouver"
    assert params["language"] == "en"


@pytest.mark.parametrize(
    "city",
    ["Vancouver, Washington", "Vancouver, washington", "Vancouver,United States", "Vancouver, US"],
)
def test_qualifier_picks_vancouver_wa(city: str) -> None:
    api = FakeOpenMeteo(vancouver_routes())
    report = get_weather(city, date(2026, 12, 24), 4, http=api.client)
    assert (report.city, report.region, report.country) == (
        "Vancouver",
        "Washington",
        "United States",
    )
    assert api.params(FORECAST)["timezone"] == "America/Los_Angeles"
    assert api.params(FORECAST)["latitude"] == "45.63873"


def test_state_abbreviation_does_not_fall_back_to_bc() -> None:
    # "WA" matches no admin1, country or country_code, so it must fail rather than pick BC.
    api = FakeOpenMeteo({GEOCODING: respond(200, fixture("geocode_vancouver.json"))})
    with pytest.raises(WeatherToolError, match="Washington"):
        get_weather("Vancouver, WA", date(2026, 12, 24), 4, http=api.client)


def test_qualifier_is_not_sent_to_open_meteo() -> None:
    api = FakeOpenMeteo(vancouver_routes())
    get_weather("Vancouver, Washington", date(2026, 12, 24), 4, http=api.client)
    assert api.params(GEOCODING)["name"] == "Vancouver"


def test_unmatched_qualifier_raises_with_candidates() -> None:
    api = FakeOpenMeteo({GEOCODING: respond(200, fixture("geocode_vancouver.json"))})
    with pytest.raises(WeatherToolError) as excinfo:
        get_weather("Vancouver, Nowhere", date(2026, 12, 24), 4, http=api.client)
    message = str(excinfo.value)
    assert "Nowhere" in message
    assert "Vancouver (British Columbia, Canada)" in message
    assert "Vancouver (Washington, United States)" in message
    assert len(api.requests) == 1  # no forecast request


@pytest.mark.parametrize(
    "body",
    [fixture("geocode_no_match.json"), {"results": []}],
    ids=["results-missing", "results-empty"],
)
def test_unknown_city_raises_naming_the_city(body: Any) -> None:
    api = FakeOpenMeteo({GEOCODING: respond(200, body)})
    with pytest.raises(WeatherToolError, match="Xqzvbnmlt"):
        get_weather("Xqzvbnmlt", date(2026, 12, 24), 1, http=api.client)
    assert len(api.requests) == 1  # no forecast request after a failed lookup


# --- forecast ---


def test_forecast_request_params() -> None:
    api = FakeOpenMeteo(vancouver_routes())
    get_weather("Vancouver", date(2026, 12, 24), 4, http=api.client)
    params = api.params(FORECAST)
    assert params["latitude"] == "49.24966"
    assert params["longitude"] == "-123.11934"
    assert params["timezone"] == "America/Vancouver"  # local days, not GMT days
    assert params["start_date"] == "2026-12-24"
    assert params["end_date"] == "2026-12-27"  # start + days - 1
    assert set(params["daily"].split(",")) == {
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_probability_max",
    }


def test_one_day_uses_same_start_and_end() -> None:
    api = FakeOpenMeteo(vancouver_routes())
    get_weather("Vancouver", date(2026, 12, 26), 1, http=api.client)
    params = api.params(FORECAST)
    assert params["start_date"] == params["end_date"] == "2026-12-26"


def test_parses_recorded_forecast() -> None:
    api = FakeOpenMeteo(vancouver_routes())
    report = get_weather("Vancouver", date(2026, 12, 24), 4, http=api.client)
    assert [d.date for d in report.days] == [
        date(2026, 12, 24),
        date(2026, 12, 25),
        date(2026, 12, 26),
        date(2026, 12, 27),
    ]
    saturday = report.days[2]
    assert saturday == DayWeather(date=date(2026, 12, 26), high_c=6.0, low_c=2.1, rain_prob=97)
    assert saturday.is_rainy


def test_report_json_carries_is_rainy_for_the_model() -> None:
    api = FakeOpenMeteo(vancouver_routes())
    report = get_weather("Vancouver", date(2026, 12, 24), 4, http=api.client)
    dumped = json.loads(report.model_dump_json())
    assert dumped["country"] == "Canada"
    assert dumped["days"][2]["rain_prob"] == 97
    assert dumped["days"][2]["is_rainy"] is True


@pytest.mark.parametrize(
    ("rain_prob", "expected"),
    [(59, False), (60, True), (100, True), (0, False), (None, False)],
)
def test_is_rainy_threshold(rain_prob: int | None, expected: bool) -> None:
    day = DayWeather(date=date(2026, 12, 26), high_c=6.0, low_c=2.0, rain_prob=rain_prob)
    assert day.is_rainy is expected


def test_null_rain_probability_is_kept_as_none() -> None:
    body = fixture("forecast_vancouver.json")
    body["daily"]["precipitation_probability_max"][0] = None
    api = FakeOpenMeteo(
        {
            GEOCODING: respond(200, fixture("geocode_vancouver.json")),
            FORECAST: respond(200, body),
        }
    )
    report = get_weather("Vancouver", date(2026, 12, 24), 4, http=api.client)
    assert report.days[0].rain_prob is None
    assert report.days[0].is_rainy is False


def test_null_temperatures_are_kept_as_none() -> None:
    # The day stays in the report, so the model sees the value is missing rather than
    # getting fewer days than it asked for.
    body = fixture("forecast_vancouver.json")
    body["daily"]["temperature_2m_max"][1] = None
    body["daily"]["temperature_2m_min"][1] = None
    api = FakeOpenMeteo(
        {
            GEOCODING: respond(200, fixture("geocode_vancouver.json")),
            FORECAST: respond(200, body),
        }
    )
    report = get_weather("Vancouver", date(2026, 12, 24), 4, http=api.client)

    assert len(report.days) == 4
    christmas = report.days[1]
    assert christmas.date == date(2026, 12, 25)
    assert christmas.high_c is None
    assert christmas.low_c is None
    assert christmas.rain_prob == 96
    assert report.days[2] == DayWeather(
        date=date(2026, 12, 26), high_c=6.0, low_c=2.1, rain_prob=97
    )

    dumped = json.loads(report.model_dump_json())
    assert dumped["days"][1]["high_c"] is None
    assert dumped["days"][1]["low_c"] is None


# --- malformed responses ---


def forecast_without(key: str) -> Any:
    body = fixture("forecast_vancouver.json")
    del body["daily"][key]
    return body


def forecast_with_short_list() -> Any:
    body = fixture("forecast_vancouver.json")
    body["daily"]["temperature_2m_min"].pop()
    return body


def forecast_without_daily() -> Any:
    body = fixture("forecast_vancouver.json")
    del body["daily"]
    return body


def not_json(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, text="<html>Service temporarily unavailable</html>")


@pytest.mark.parametrize(
    "forecast",
    [
        respond(200, forecast_without_daily()),
        respond(200, forecast_without("precipitation_probability_max")),
        respond(200, forecast_with_short_list()),
        respond(
            200,
            {
                "daily": {
                    "time": ["not-a-date"],
                    "temperature_2m_max": [1.0],
                    "temperature_2m_min": [0.0],
                    "precipitation_probability_max": [10],
                }
            },
        ),
        not_json,
    ],
    ids=["no-daily", "missing-variable", "lists-differ-in-length", "bad-date", "not-json"],
)
def test_malformed_forecast_raises_weather_tool_error(forecast: Handler) -> None:
    api = FakeOpenMeteo(
        {GEOCODING: respond(200, fixture("geocode_vancouver.json")), FORECAST: forecast}
    )
    with pytest.raises(WeatherToolError, match="unexpected response"):
        get_weather("Vancouver", date(2026, 12, 24), 4, http=api.client)


@pytest.mark.parametrize(
    "geocoding",
    [
        respond(200, {"results": [{"name": "Vancouver"}]}),  # no coordinates
        respond(200, {"results": "Vancouver"}),
        not_json,
    ],
    ids=["missing-coordinates", "results-not-a-list", "not-json"],
)
def test_malformed_geocoding_raises_weather_tool_error(geocoding: Handler) -> None:
    api = FakeOpenMeteo({GEOCODING: geocoding})
    with pytest.raises(WeatherToolError, match="unexpected response"):
        get_weather("Vancouver", date(2026, 12, 24), 4, http=api.client)
    assert len(api.requests) == 1  # no forecast request after a bad lookup


# --- errors the model can act on ---


@pytest.mark.parametrize("days", [0, 17, -1])
def test_days_out_of_range_raise_before_any_request(days: int) -> None:
    api = FakeOpenMeteo({})  # any request fails the test
    with pytest.raises(WeatherToolError, match="16"):
        get_weather("Vancouver", date(2026, 12, 24), days, http=api.client)
    assert api.requests == []


def test_open_meteo_400_reason_is_passed_on() -> None:
    api = FakeOpenMeteo(
        {
            GEOCODING: respond(200, fixture("geocode_vancouver.json")),
            FORECAST: respond(400, fixture("forecast_out_of_range.json")),
        }
    )
    with pytest.raises(WeatherToolError) as excinfo:
        get_weather("Vancouver", date(2027, 2, 1), 3, http=api.client)
    assert "out of allowed range from 2026-09-22 to 2027-01-08" in str(excinfo.value)


def test_server_error_raises_weather_tool_error() -> None:
    api = FakeOpenMeteo({GEOCODING: respond(503, {"error": True, "reason": "busy"})})
    with pytest.raises(WeatherToolError, match="unavailable"):
        get_weather("Vancouver", date(2026, 12, 24), 1, http=api.client)


def test_timeout_raises_weather_tool_error() -> None:
    def time_out(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("timed out", request=request)

    api = FakeOpenMeteo({GEOCODING: time_out})
    with pytest.raises(WeatherToolError, match="unavailable"):
        get_weather("Vancouver", date(2026, 12, 24), 1, http=api.client)


def test_default_client_has_8_second_timeout() -> None:
    with make_http_client() as client:
        assert client.timeout == httpx2.Timeout(8.0)
