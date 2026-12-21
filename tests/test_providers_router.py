import pytest

from llmgateway.providers import ProviderError, ProviderRegistry, count_tokens, default_providers
from llmgateway.router import NoEligibleProviderError, Router
from tests.conftest import make_provider


def test_registry_has_three_mock_providers_with_distinct_profiles():
    registry = ProviderRegistry()
    assert len(registry) == 3
    costs = sorted(p.cost_per_1k_tokens for p in registry.all())
    qualities = sorted(p.quality for p in registry.all())
    assert costs == [0.002, 0.008, 0.030]
    assert qualities == [0.72, 0.88, 0.97]


def test_count_tokens_whitespace_rule():
    assert count_tokens("") == 0
    assert count_tokens("   ") == 0
    assert count_tokens("hello world") == 2
    assert count_tokens("  one   two three ") == 3


def test_provider_output_is_deterministic():
    p1 = make_provider()
    p2 = make_provider()
    r1 = p1.complete("explain gravity simply")
    r2 = p2.complete("explain gravity simply")
    assert r1 == r2
    response, in_tok, out_tok, latency = r1
    assert in_tok == 3
    assert 8 <= out_tok <= 31
    assert len(response.split()) == out_tok
    assert latency == 10.0  # jitter 0 in the test provider


def test_provider_cost_math():
    p = make_provider(cost=0.008)
    # 1500 tokens at $0.008 per 1k = $0.012
    assert p.cost_for(1000, 500) == pytest.approx(0.012)
    assert p.cost_for(0, 0) == 0.0


def test_provider_forced_failure():
    p = make_provider()
    p.fail_next_n = 1
    with pytest.raises(ProviderError):
        p.complete("hello there")
    p.complete("hello there")  # second call succeeds


def test_router_picks_cheapest_overall_at_zero_floor():
    router = Router(ProviderRegistry())
    assert router.select(0.0).name == "mock-mini"


def test_router_quality_floor_excludes_cheap_low_quality():
    router = Router(ProviderRegistry())
    assert router.select(0.80).name == "mock-standard"
    assert router.select(0.90).name == "mock-premium"


def test_router_ranking_is_cheapest_first():
    router = Router(ProviderRegistry())
    names = [p.name for p in router.rank(0.0)]
    assert names == ["mock-mini", "mock-standard", "mock-premium"]


def test_router_raises_when_no_provider_meets_floor():
    router = Router(ProviderRegistry())
    with pytest.raises(NoEligibleProviderError):
        router.rank(0.99)


def test_router_rejects_invalid_floor():
    router = Router(ProviderRegistry())
    with pytest.raises(ValueError):
        router.rank(1.5)


def test_default_providers_are_fresh_instances():
    a, b = default_providers(), default_providers()
    a[0].complete("some prompt here")
    assert a[0].calls == 1
    assert b[0].calls == 0
