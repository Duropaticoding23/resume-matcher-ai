import pytest

from matcher.api.cache_key import cache_key
from matcher.api.cost_model import cost_per_call, naive, tiered_lazy
from matcher.api.latency_bench import percentile, summarize


# ---- cost math ----------------------------------------------------------
def test_cost_per_call_matches_reference_rate():
    assert round(cost_per_call(), 6) == 0.000285


def test_naive_eager_costs_570_dollars_for_2m_calls():
    s = naive()
    assert s.llm_calls == 2_000_000 and s.llm_cost == 570.00 and s.total_cost == 595.00
    assert s.input_tokens == 1_800_000_000 and s.output_tokens == 500_000_000


def test_tiered_lazy_without_cache_is_200k_calls():
    s = tiered_lazy(0.0)
    assert s.llm_calls == 200_000 and s.llm_cost == 57.00


def test_tiered_lazy_with_45_percent_cache_hits():
    s = tiered_lazy(0.45)
    assert s.llm_calls == 110_000 and s.llm_cost == 31.35 and s.total_cost == 56.35
    assert s.input_tokens == 99_000_000 and s.output_tokens == 27_500_000


def test_savings_are_about_94_percent_on_llm_spend():
    saved = 1 - tiered_lazy(0.45).llm_cost / naive().llm_cost
    assert round(saved * 100, 1) == 94.5


def test_invalid_hit_rate_is_rejected():
    with pytest.raises(ValueError):
        tiered_lazy(1.5)


# ---- percentiles --------------------------------------------------------
def test_nearest_rank_percentiles_on_1_to_100():
    values = [float(i) for i in range(1, 101)]
    assert (percentile(values, 50), percentile(values, 95), percentile(values, 99)) == (50.0, 95.0, 99.0)
    s = summarize(list(reversed(values)))  # unsorted input is fine
    assert s["p95"] == 95.0 and s["max"] == 100.0


def test_percentile_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        percentile([], 95)


# ---- cache key ----------------------------------------------------------
BASE = dict(job_id="J17", model_version="hybrid-v1.0")


def test_key_is_deterministic_and_order_and_alias_insensitive():
    a = cache_key(["Python", "NodeJS", "SQL"], **BASE)
    b = cache_key(["sql ", "node.js", "python", "PYTHON"], **BASE)
    assert a == b and a.startswith("advice:v1:") and len(a) == len("advice:v1:") + 64


@pytest.mark.parametrize("change", [
    {"job_id": "J18"}, {"model_version": "hybrid-v1.1"}, {"job_content_hash": "abc"},
    {"taxonomy_version": "t2"}, {"prompt_version": "p2"}, {"llm_model": "other"},
])
def test_any_versioned_input_changes_the_key(change):
    assert cache_key(["python"], **{**BASE, **change}) != cache_key(["python"], **BASE)


def test_different_skills_give_different_keys():
    assert cache_key(["python"], **BASE) != cache_key(["python", "docker"], **BASE)


def test_no_pii_in_key_and_pii_in_skills_does_not_change_it():
    k1 = cache_key(["python", "ali@example.com", "0300-1234567"], **BASE)
    k2 = cache_key(["python", "bob@example.com", "0301-7654321"], **BASE)
    assert k1 == k2                      # redacted before hashing
    assert "ali" not in k1 and "0300" not in k1


def test_field_boundaries_cannot_collide():
    assert cache_key(["a"], job_id="bc", model_version="d") != cache_key(["a"], job_id="b", model_version="cd")
