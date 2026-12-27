"""Ask the weather agent one question live and print its log, answer, tokens and cost (issue #8).

Calls Claude Haiku 5.5 and Open-Meteo for real. Run from apps/api, loading the key from .env:

    uv run --env-file ../../.env python -m scripts.weather_agent
    uv run --env-file ../../.env python -m scripts.weather_agent "Is Lisbon sunny this weekend?"
"""

import argparse
import logging
import os
import sys
from datetime import date

import anthropic

from app.agent import run_agent
from app.tools.weather import ATTRIBUTION

DEFAULT_QUESTION = "温哥华这周六适合爬山吗？"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the weather agent a question.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--max-turns", type=int, default=5)
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Add it to .env at the repo root.")

    # Show the agent's own log lines, not the HTTP request lines of httpx2 and anthropic.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("app").setLevel(logging.INFO)

    print(f"Question: {args.question}\n")
    result = run_agent(
        args.question,
        client=anthropic.Anthropic(),
        today=date.today(),
        max_turns=args.max_turns,
    )

    print()
    print(result.answer)
    print()
    print(f"Stop reason:   {result.stop_reason}")
    print(f"Turns:         {result.turns}")
    print(f"Input tokens:  {result.input_tokens}")
    print(f"Output tokens: {result.output_tokens}")
    print(f"Cost: ${result.cost_usd:.4f}")
    print()
    print(ATTRIBUTION)

    if result.stop_reason != "end_turn":
        print(f"Warning: the agent stopped with {result.stop_reason!r}, not a final answer.")
        sys.exit(1)


if __name__ == "__main__":
    main()
