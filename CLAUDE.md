# Itinera

Bilingual multi-agent trip planner: Claude agents plan day-by-day itineraries from live weather, places and routes data.

## Layout

- `apps/api`: Python 3.12 and FastAPI backend, managed with uv
- `apps/web`: empty for now; the Next.js frontend comes later
- `docs/adr`: architecture decision records

## Commands

Run these from `apps/api`:

```sh
uv sync                                # install dependencies
uv run uvicorn app.main:app --reload   # start the API on localhost:8000
uv run ruff check .                    # lint
uv run ruff format .                   # format
uv run mypy .                          # type check
uv run pytest                          # test
```

CI runs lint, format check, type check and tests on every PR. Run all four before calling work done.

## Python conventions

- Add dependencies with `uv add` (`uv add --dev` for tooling), never pip. Commit `uv.lock`.
- Type every function, tests included. mypy runs in strict mode; fix the type where you can. Never add a bare `# type: ignore`. An ignore is allowed only with a specific error code and a comment on the same line saying why, for example `# type: ignore[prop-decorator]  # mypy can't type decorators on @property`.
- Return Pydantic models from endpoints, not bare dicts.
- Every endpoint has a test in `apps/api/tests`.

## Workflow

- Every change starts from a GitHub issue. Stay within its scope, including its "Out of scope" section.
- Name branches `type/issue-description`, for example `chore/1-repo-setup`.
- Never push to `main`. All changes go through a PR that links its issue with `Closes #N`.
- Commit messages use Conventional Commits: `feat:`, `fix:`, `test:`, `docs:`, `chore:`.

## Learning mode

- For model calls, structured output, tool calling and the agent loop: explain the approach first, let the project owner write the first version, then review their code. Do not write this code for them.
- Boilerplate (config, routing, database, UI) can be written directly.

## Secrets

- Real keys live only in `.env`, which is git-ignored. Never commit one or put a key in code, tests or logs.
- Never read, print or edit any `.env` file. To see which variables exist, read `.env.example`.
- When adding an environment variable, add its name with an empty value to `.env.example`.

## Architecture decisions

- Significant choices (language, framework, data store, agent design) get an ADR in `docs/adr`, named `NNN-short-title.md`, using the same headings as ADR-001.
- The project owner writes `docs/adr/001-python-backend.md`. Do not fill it in.
