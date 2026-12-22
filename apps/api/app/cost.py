"""Cost of a Claude Haiku 5.5 call, from the token counts in ``response.usage``.

Rates are USD per million tokens. Haiku 5.5 has two rate cards, chosen by prompt length.
Source: https://platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-15).

Thinking tokens are already included in ``usage.output_tokens`` and billed at the output
rate, so they need no separate term here.
"""

TOKENS_PER_MILLION = 1_000_000

LONG_PROMPT_THRESHOLD = 100_000

INPUT_USD_PER_MTOK = 0.10
OUTPUT_USD_PER_MTOK = 0.50

LONG_PROMPT_INPUT_USD_PER_MTOK = 0.50
LONG_PROMPT_OUTPUT_USD_PER_MTOK = 2.50


def calculate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Return the USD cost of one call with the given input and output token counts."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")

    if input_tokens > LONG_PROMPT_THRESHOLD:
        input_rate = LONG_PROMPT_INPUT_USD_PER_MTOK
        output_rate = LONG_PROMPT_OUTPUT_USD_PER_MTOK
    else:
        input_rate = INPUT_USD_PER_MTOK
        output_rate = OUTPUT_USD_PER_MTOK

    return (input_tokens * input_rate + output_tokens * output_rate) / TOKENS_PER_MILLION
