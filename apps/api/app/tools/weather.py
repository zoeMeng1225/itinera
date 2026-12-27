"""Daily weather for a city from Open-Meteo: geocoding, then the daily forecast (issue #8).

Open-Meteo is free and needs no API key on its non-commercial endpoints. Its data is licensed
under CC BY 4.0 and must be credited wherever it is shown: "Weather data by Open-Meteo.com"
with a link to https://open-meteo.com/. Commercial use needs an API key and the ``customer-``
hosts. Docs: https://open-meteo.com/en/docs (checked 2026-12-23).
"""

from datetime import date, timedelta
from typing import Any, Self

import httpx2
from pydantic import BaseModel, ValidationError, computed_field, model_validator

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

TIMEOUT_SECONDS = 8.0
MAX_FORECAST_DAYS = 16  # Open-Meteo forecasts today plus 15 days
GEOCODING_CANDIDATES = 10
RAINY_THRESHOLD_PERCENT = 60

DAILY_VARIABLES = "temperature_2m_max,temperature_2m_min,precipitation_probability_max"

ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0) https://open-meteo.com/"


class WeatherToolError(Exception):
    """A problem the model can act on, such as an unknown city or a date out of range.

    The message is written for the model: it goes back as an error tool result.
    """


class DayWeather(BaseModel):
    date: date
    # Open-Meteo can return null for any daily value; the day is kept so the gap is visible.
    high_c: float | None
    low_c: float | None
    rain_prob: int | None  # daily max precipitation probability, %

    @computed_field  # type: ignore[prop-decorator]  # mypy can't type decorators on @property; see Pydantic computed_field docs
    @property
    def is_rainy(self) -> bool:
        return self.rain_prob is not None and self.rain_prob >= RAINY_THRESHOLD_PERCENT


class WeatherReport(BaseModel):
    """The forecast plus the place it was resolved to, so the model sees which city was found."""

    city: str
    region: str | None
    country: str | None
    timezone: str
    days: list[DayWeather]


class _Place(BaseModel):
    name: str
    latitude: float
    longitude: float
    admin1: str | None = None
    country: str | None = None
    country_code: str | None = None
    timezone: str = "auto"
    population: int | None = None


class _GeocodingResponse(BaseModel):
    # Open-Meteo leaves "results" out entirely when nothing matches.
    results: list[_Place] | None = None


class _Daily(BaseModel):
    time: list[date]
    temperature_2m_max: list[float | None]
    temperature_2m_min: list[float | None]
    precipitation_probability_max: list[int | None]

    @model_validator(mode="after")
    def _same_length(self) -> Self:
        lengths = {
            len(self.time),
            len(self.temperature_2m_max),
            len(self.temperature_2m_min),
            len(self.precipitation_probability_max),
        }
        if len(lengths) != 1:
            raise ValueError("daily lists differ in length")
        return self


class _ForecastResponse(BaseModel):
    timezone: str | None = None
    daily: _Daily


def make_http_client() -> httpx2.Client:
    return httpx2.Client(timeout=TIMEOUT_SECONDS)


def get_weather(
    city: str, start_date: date, days: int, *, http: httpx2.Client | None = None
) -> WeatherReport:
    """Return the daily forecast for ``days`` days from ``start_date`` in ``city``.

    Raises WeatherToolError for anything the model could fix or should know about.
    """
    if not 1 <= days <= MAX_FORECAST_DAYS:
        raise WeatherToolError(
            f"days must be between 1 and {MAX_FORECAST_DAYS}; got {days}. "
            f"Open-Meteo forecasts at most {MAX_FORECAST_DAYS} days ahead."
        )

    if http is None:
        with make_http_client() as client:
            return _get_weather(client, city, start_date, days)
    return _get_weather(http, city, start_date, days)


def _get_weather(http: httpx2.Client, city: str, start_date: date, days: int) -> WeatherReport:
    place = _geocode(http, city)
    end_date = start_date + timedelta(days=days - 1)
    body = _get_json(
        http,
        FORECAST_URL,
        {
            "latitude": place.latitude,
            "longitude": place.longitude,
            "daily": DAILY_VARIABLES,
            # Required for daily data; without it the days are GMT days, not local ones.
            "timezone": place.timezone,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
        },
    )
    forecast = _parse(_ForecastResponse, body)
    daily = forecast.daily
    return WeatherReport(
        city=place.name,
        region=place.admin1,
        country=place.country,
        timezone=forecast.timezone or place.timezone,
        days=[
            DayWeather(date=day, high_c=high, low_c=low, rain_prob=rain)
            for day, high, low, rain in zip(
                daily.time,
                daily.temperature_2m_max,
                daily.temperature_2m_min,
                daily.precipitation_probability_max,
                strict=True,  # lengths were checked by _Daily
            )
        ],
    )


def _geocode(http: httpx2.Client, city: str) -> _Place:
    """Resolve "Vancouver" or "Vancouver, Washington" to one place.

    Only the part before the first comma is sent to Open-Meteo. The rest, if any, is a region
    or country that we match ourselves against admin1, country or country_code, so the
    filtering doesn't depend on how Open-Meteo reads a qualified name.
    """
    name, _, qualifier = city.partition(",")
    name, qualifier = name.strip(), qualifier.strip()

    body = _get_json(
        http,
        GEOCODING_URL,
        {"name": name, "count": GEOCODING_CANDIDATES, "language": "en", "format": "json"},
    )
    places = _parse(_GeocodingResponse, body).results or []
    if not places:
        raise WeatherToolError(
            f"No place found for {city!r}. Try the English city name, optionally with the "
            "region or country, e.g. 'Vancouver, Washington'."
        )

    if qualifier:
        matching = [place for place in places if _in_region(place, qualifier)]
        if not matching:
            candidates = "; ".join(_describe(place) for place in places)
            raise WeatherToolError(
                f"No place named {name!r} in {qualifier!r}. Candidates found: {candidates}."
            )
        places = matching

    return _best_match(name, places)


def _in_region(place: _Place, qualifier: str) -> bool:
    wanted = qualifier.casefold()
    fields = (place.admin1, place.country, place.country_code)
    return any(field is not None and field.casefold() == wanted for field in fields)


def _describe(place: _Place) -> str:
    where = ", ".join(part for part in (place.admin1, place.country) if part)
    return f"{place.name} ({where})" if where else place.name


def _best_match(name: str, places: list[_Place]) -> _Place:
    """An exact name match first, then the largest population.

    Population alone is not enough: "Vancouver Island" outnumbers the city of Vancouver.
    """
    wanted = name.casefold()
    exact = [place for place in places if place.name.casefold() == wanted]
    candidates = exact or places
    return max(candidates, key=lambda place: place.population or 0)


UNEXPECTED_RESPONSE = "Weather service returned an unexpected response."


def _parse[ModelT: BaseModel](model: type[ModelT], body: object) -> ModelT:
    """Validate a response body, so a malformed one becomes a WeatherToolError, not a crash."""
    try:
        return model.model_validate(body)
    except ValidationError as err:
        raise WeatherToolError(UNEXPECTED_RESPONSE) from err


def _get_json(http: httpx2.Client, url: str, params: dict[str, Any]) -> object:
    try:
        response = http.get(url, params=params)
    except httpx2.HTTPError as err:
        raise WeatherToolError(f"Weather service unavailable: {err}") from err

    if response.status_code == 400:
        reason = _error_reason(response)
        raise WeatherToolError(f"Open-Meteo rejected the request: {reason}")
    if response.is_error:
        raise WeatherToolError(f"Weather service unavailable (HTTP {response.status_code}).")

    try:
        body: object = response.json()
    except ValueError as err:  # not JSON, e.g. an HTML error page from a proxy
        raise WeatherToolError(UNEXPECTED_RESPONSE) from err
    return body


def _error_reason(response: httpx2.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text
    reason = body.get("reason") if isinstance(body, dict) else None
    return str(reason) if reason else response.text
