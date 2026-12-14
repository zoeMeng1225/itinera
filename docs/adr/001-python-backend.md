# ADR-001: Use Python for the backend
## Status
Accepted (2026-12-10)
## Context

Itinera is a multi-agent trip planner. The backend has to orchestrate several
Claude agents, call external APIs (Google Places, Routes, Open-Meteo), validate
structured model output, and run an eval suite. A single planning run takes one
to two minutes, so it needs a long-running server, not serverless functions.

My strongest language is JavaScript, and I also write TypeScript. I have four
years of React experience. Python is newer to me, and I'm building this project
partly to move toward AI engineering roles.

## Decision
Write the backend in Python with FastAPI, managed with uv. Keep the frontend in
TypeScript with Next.js.

## Alternatives considered
**TypeScript for the whole stack (Node + LangGraph JS).** One language across
the project, and the fastest path for me. I didn't choose it because most AI
engineering roles and tooling are Python-first: the Anthropic SDK, LangGraph and
most eval libraries usually get new features in Python first, Pydantic is
Python-only, and most docs and examples assume Python.

## Trade-offs
- I'm slower in Python at first, so the first few tickets will take longer.
- Two languages means two sets of tooling (uv, ruff, mypy, pytest on one side,
  pnpm and Vitest on the other).
- To keep the frontend and backend in sync, FastAPI generates an OpenAPI schema
  and the frontend generates TypeScript types from it, so types are never
  written twice.
- If Python clearly slows the project down, I'll revisit this decision and
  switch the backend to TypeScript.
