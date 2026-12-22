import pytest

from app.cost import calculate_cost_usd


def test_zero_tokens_cost_nothing() -> None:
    assert calculate_cost_usd(0, 0) == 0


def test_typical_call() -> None:
    # 50 * 0.10 / 1M + 3000 * 0.50 / 1M
    assert calculate_cost_usd(50, 3_000) == pytest.approx(0.001505)


def test_input_only() -> None:
    # 100_000 * 0.10 / 1M: at the threshold, so the standard input rate
    assert calculate_cost_usd(100_000, 0) == pytest.approx(0.01)


def test_output_only() -> None:
    assert calculate_cost_usd(0, 1_000_000) == pytest.approx(0.50)


def test_prompt_at_threshold_uses_standard_rates() -> None:
    assert calculate_cost_usd(100_000, 1_000) == pytest.approx(0.0105)


def test_prompt_over_threshold_uses_long_prompt_rates() -> None:
    # 100_001 * 0.50 / 1M + 1000 * 2.50 / 1M
    assert calculate_cost_usd(100_001, 1_000) == pytest.approx(0.0525005)


@pytest.mark.parametrize(("input_tokens", "output_tokens"), [(-1, 0), (0, -1)])
def test_negative_tokens_raise(input_tokens: int, output_tokens: int) -> None:
    with pytest.raises(ValueError):
        calculate_cost_usd(input_tokens, output_tokens)
