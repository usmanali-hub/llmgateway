import pytest

from llmgateway import Gateway
from llmgateway.providers import MockProvider, default_providers


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def providers():
    return default_providers()


@pytest.fixture
def gateway(providers):
    return Gateway(providers=providers)


def make_provider(name="p1", cost=0.005, quality=0.9, failure_rate=0.0, seed=7, **kw):
    return MockProvider(
        name=name,
        cost_per_1k_tokens=cost,
        quality=quality,
        base_latency_ms=10.0,
        latency_jitter_ms=0.0,
        failure_rate=failure_rate,
        seed=seed,
        **kw,
    )
