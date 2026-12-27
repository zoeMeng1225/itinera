# itinera
Bilingual multi-agent trip planner: Claude agents plan day-by-day itineraries from live weather, places and routes data.

## Layout

- `apps/api`: Python 3.12 and FastAPI backend, managed with [uv](https://docs.astral.sh/uv/)
- `apps/web`: frontend (coming later)
- `docs/adr`: architecture decision records

## Getting started

Install uv, then from `apps/api`:

```sh
uv sync                                # installs Python 3.12 and dependencies
uv run uvicorn app.main:app --reload   # API on http://localhost:8000
```

Copy `.env.example` to `.env` at the repo root and fill in values when they are needed.

## Checks

CI runs these on every pull request. Run them from `apps/api`:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy .
uv run pytest
```

## Data sources

Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Wherever Open-Meteo data is shown,
credit it with a link to open-meteo.com.

The free Open-Meteo API used here is for non-commercial use only. Commercial use needs an
Open-Meteo API key and its `customer-` endpoints.
