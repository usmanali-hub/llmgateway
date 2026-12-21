import pytest

from llmgateway import Gateway
from llmgateway.gateway import (
    AllProvidersFailedError,
    BudgetRejectedError,
    GatewayError,
    RateLimitedError,
)
from tests.conftest import make_provider


def test_record_structure_and_routing_choice(gateway):
    record = gateway.complete("explain gravity simply please", quality_floor=0.80)
    assert record.success
    assert record.provider == "mock-standard"  # cheapest meeting 0.80
    assert record.cache_hit is False
    assert record.cache_type == "none"
    assert record.input_tokens == 4
    assert record.total_tokens == record.input_tokens + record.output_tokens
    assert record.cost_usd == pytest.approx(record.total_tokens / 1000 * 0.008)
    assert record.latency_ms >= 45.0
    assert record.attempts == 1
    assert record.retries == 0
    data = record.to_dict()
    for key in ["provider", "cache_hit", "cost_usd", "latency_ms", "retries", "total_tokens"]:
        assert key in data


def test_second_identical_request_is_cache_hit_with_zero_cost(gateway):
    first = gateway.complete("write a haiku about autumn leaves")
    second = gateway.complete("write a haiku about autumn leaves")
    assert second.cache_hit is True
    assert second.cache_type == "exact"
    assert second.cost_usd == 0.0
    assert second.response == first.response
    assert gateway.costs.total_cost_usd == pytest.approx(first.cost_usd)
    assert gateway.costs.cache_hits == 1


def test_normalized_cache_hit_through_gateway(gateway):
    gateway.complete("Write A Haiku About Autumn")
    record = gateway.complete("  write   a haiku about autumn ")
    assert record.cache_hit is True
    assert record.cache_type == "normalized"
    assert record.cost_usd == 0.0


def test_cache_respects_quality_floor(gateway):
    gateway.complete("explain the water cycle please", quality_floor=0.0)  # mock-mini, 0.72
    record = gateway.complete("explain the water cycle please", quality_floor=0.90)
    assert record.cache_hit is False
    assert record.provider == "mock-premium"


def test_fallback_to_next_provider_on_failure():
    cheap = make_provider(name="cheap", cost=0.001, quality=0.9, seed=1)
    cheap.always_fail = True
    backup = make_provider(name="backup", cost=0.005, quality=0.9, seed=2)
    gw = Gateway(providers=[cheap, backup], retries_per_provider=0)
    record = gw.complete("hello fallback world")
    assert record.success
    assert record.provider == "backup"
    assert record.attempts == 2
    assert record.retries == 1


def test_retry_same_provider_before_fallback():
    flaky = make_provider(name="flaky", cost=0.001, quality=0.9, seed=1)
    flaky.fail_next_n = 1
    backup = make_provider(name="backup", cost=0.005, quality=0.9, seed=2)
    gw = Gateway(providers=[flaky, backup], retries_per_provider=1)
    record = gw.complete("hello retry world")
    assert record.provider == "flaky"  # retry on same provider succeeded
    assert record.attempts == 2
    assert record.retries == 1


def test_all_providers_fail_raises_with_record_and_bounded_attempts():
    a = make_provider(name="a", cost=0.001, seed=1)
    b = make_provider(name="b", cost=0.002, seed=2)
    a.always_fail = b.always_fail = True
    gw = Gateway(providers=[a, b], retries_per_provider=1)
    with pytest.raises(AllProvidersFailedError) as excinfo:
        gw.complete("doomed prompt here")
    record = excinfo.value.record
    assert record.success is False
    assert record.attempts == 4  # 2 providers x (1 try + 1 retry), bounded
    assert record.retries == 3
    assert gw.records[-1] is record
    assert gw.stats()["failure_rate"] == 1.0


def test_budget_reject_mode():
    gw = Gateway(providers=[make_provider(cost=0.008)], budget_usd=0.000001, budget_mode="reject")
    with pytest.raises(BudgetRejectedError):
        gw.complete("this request costs more than the budget")
    assert gw.costs.total_cost_usd == 0.0  # nothing was charged


def test_budget_downgrade_mode_uses_cheaper_provider():
    cheap = make_provider(name="cheap", cost=0.001, quality=0.72, seed=1)
    premium = make_provider(name="premium", cost=0.030, quality=0.97, seed=2)
    # Budget fits cheap but not premium for this prompt.
    cheap_cost = cheap.estimate_cost("downgrade me please now")
    premium_cost = premium.estimate_cost("downgrade me please now")
    gw = Gateway(
        providers=[cheap, premium],
        budget_usd=(cheap_cost + premium_cost) / 2,
        budget_mode="downgrade",
    )
    record = gw.complete("downgrade me please now", quality_floor=0.90)
    assert record.provider == "cheap"
    assert record.downgraded is True
    assert record.provider_quality == pytest.approx(0.72)


def test_budget_downgrade_rejects_when_nothing_affordable():
    gw = Gateway(
        providers=[make_provider(cost=0.008)],
        budget_usd=0.0000001,
        budget_mode="downgrade",
    )
    with pytest.raises(BudgetRejectedError):
        gw.complete("nothing fits this tiny budget")


def test_rate_limit_falls_back_to_next_provider(clock):
    first = make_provider(name="first", cost=0.001, quality=0.9, seed=1)
    second = make_provider(name="second", cost=0.002, quality=0.9, seed=2)
    gw = Gateway(
        providers=[first, second],
        rate_limits={"first": (0.5, 0.0)},  # capacity below 1 token: never acquires
        clock=clock,
    )
    record = gw.complete("rate limit fallback please")
    assert record.provider == "second"
    assert record.rate_limited_providers == ["first"]


def test_all_rate_limited_raises(clock):
    only = make_provider(name="only", cost=0.001, quality=0.9, seed=1)
    gw = Gateway(providers=[only], rate_limits={"only": (1, 0.0)}, clock=clock)
    gw.complete("first request goes through")
    gw.cache._exact.clear()  # avoid cache hit masking the limiter
    gw.cache._normalized.clear()
    with pytest.raises(RateLimitedError):
        gw.complete("second request is limited")


def test_empty_prompt_rejected(gateway):
    with pytest.raises(ValueError):
        gateway.complete("   ")


def test_unmeetable_quality_floor_raises_gateway_error(gateway):
    with pytest.raises(GatewayError):
        gateway.complete("impossible quality request", quality_floor=0.99)


def test_stats_aggregate(gateway):
    gateway.complete("first unique prompt here")
    gateway.complete("first unique prompt here")  # cache hit
    gateway.complete("second unique prompt here")
    stats = gateway.stats()
    assert stats["requests"] == 3
    assert stats["successes"] == 3
    assert stats["failures"] == 0
    assert stats["cache"]["hits_exact"] == 1
    assert stats["costs"]["billable_requests"] == 2
    assert stats["costs"]["cache_hits"] == 1
