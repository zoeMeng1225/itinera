"""Plan a trip with one Claude call and print the itinerary, tokens and cost."""

import argparse
import os
import sys

import anthropic
from anthropic.types import TextBlock

from app.cost import calculate_cost_usd

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 16_000

SYSTEM_PROMPTS = {
    "v1": "You are a travel planner. Write a day-by-day itinerary for the user's trip.",
    "v2": (
        "You are a travel planner. Write a day-by-day itinerary for the user's trip. "
        "Split each day into morning, afternoon and evening. "
        "Give an estimated cost for each day and a total at the end. "
        "Keep it under 300 words and use plain text, no markdown."
    ),
}


def main() -> None:
    # 1. Read the command-line arguments
    parser = argparse.ArgumentParser(description="Plan a trip with Claude.")
    parser.add_argument("request", help="Trip request, e.g. 'Vancouver, 3 days, likes nature'")
    parser.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    args = parser.parse_args()

    # 2. Check the API key before doing anything else
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Add it to .env at the repo root.")

    # 3. Create the client (it reads the key from the environment by itself)
    client = anthropic.Anthropic()

    # 4. call the model
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPTS[args.prompt],
        messages=[{"role": "user", "content": args.request}],
    )

    # 5. TODO: join the text blocks and check stop_reason
    itinerary = "\n".join(block.text for block in response.content if isinstance(block, TextBlock))

    if response.stop_reason == "refusal":
        sys.exit("The model declined this request.")
    elif response.stop_reason == "max_tokens":
        print("Warning: the itinerary was cut off by max_tokens and may be incomplete.")

    # 6. print the itinerary, token counts and cost
    cost = calculate_cost_usd(response.usage.input_tokens, response.usage.output_tokens)

    print(itinerary)
    print()
    print(f"Input tokens:  {response.usage.input_tokens}")
    print(f"Output tokens: {response.usage.output_tokens}")
    print(f"Cost: ${cost:.4f}")


if __name__ == "__main__":
    main()
