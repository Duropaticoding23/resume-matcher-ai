"""Monthly cost model for LLM career tips (reference prices from the task brief)."""
from __future__ import annotations

from dataclasses import dataclass

IN_PRICE_PER_M = 0.15     # USD per 1M input tokens
OUT_PRICE_PER_M = 0.60    # USD per 1M output tokens
IN_TOKENS, OUT_TOKENS = 900, 250
VPS_PER_MONTH = 25.0
VIEWS_PER_MONTH = 100_000
JOBS_PER_PAGE = 20
CLICKS_PER_VIEW = 2


def cost_per_call() -> float:
    return IN_TOKENS * IN_PRICE_PER_M / 1e6 + OUT_TOKENS * OUT_PRICE_PER_M / 1e6


@dataclass(frozen=True)
class Scenario:
    name: str
    llm_calls: int
    input_tokens: int
    output_tokens: int
    llm_cost: float
    total_cost: float


def scenario(name: str, llm_calls: float) -> Scenario:
    calls = round(llm_calls)
    llm = round(calls * cost_per_call(), 2)
    return Scenario(name, calls, calls * IN_TOKENS, calls * OUT_TOKENS, llm, round(llm + VPS_PER_MONTH, 2))


def naive() -> Scenario:
    return scenario("Naive eager (all 20 jobs)", VIEWS_PER_MONTH * JOBS_PER_PAGE)


def tiered_lazy(cache_hit_rate: float = 0.0) -> Scenario:
    if not 0.0 <= cache_hit_rate <= 1.0:
        raise ValueError("cache_hit_rate must be between 0 and 1")
    calls = VIEWS_PER_MONTH * CLICKS_PER_VIEW * (1 - cache_hit_rate)
    return scenario(f"Tiered lazy (2 clicks), {cache_hit_rate:.0%} cache hits", calls)
