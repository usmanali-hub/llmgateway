"""Deterministic mock providers. No network, no API keys.

Every provider is a simulation: token counts come from whitespace
tokenization, output length and latency come from a seeded hash of the
prompt, and failures come from a seeded RNG (plus explicit test hooks).
Nothing here measures a real model.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field


class ProviderError(Exception):
    """A mock provider failed to complete a request."""


def count_tokens(text: str) -> int:
    """Whitespace tokenization: one token per whitespace-separated word.

    This is the mock's accounting rule, stated plainly so cost math in
    tests can be checked by hand. It is not a real BPE tokenizer.
    """
    if not text or not text.strip():
        return 0
    return len(text.split())


def _hash_int(*parts: str) -> int:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


@dataclass
class MockProvider:
    name: str
    cost_per_1k_tokens: float
    quality: float
    base_latency_ms: float
    latency_jitter_ms: float
    failure_rate: float
    seed: int
    fail_next_n: int = 0
    always_fail: bool = False
    _rng: random.Random = field(init=False, repr=False)
    calls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.quality <= 1.0:
            raise ValueError("quality must be in [0, 1]")
        if not 0.0 <= self.failure_rate <= 1.0:
            raise ValueError("failure_rate must be in [0, 1]")
        if self.cost_per_1k_tokens < 0:
            raise ValueError("cost_per_1k_tokens must be >= 0")
        self._rng = random.Random(self.seed)

    def estimate_output_tokens(self, prompt: str) -> int:
        """Deterministic output length: 8..31 tokens from the prompt hash."""
        return 8 + (_hash_int(self.name, prompt) % 24)

    def simulated_latency_ms(self, prompt: str) -> float:
        """Base latency plus deterministic jitter in [0, latency_jitter_ms)."""
        if self.latency_jitter_ms <= 0:
            return float(self.base_latency_ms)
        jitter = _hash_int("latency", self.name, prompt) % int(self.latency_jitter_ms * 100)
        return float(self.base_latency_ms) + jitter / 100.0

    def cost_for(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens + output_tokens) / 1000.0 * self.cost_per_1k_tokens

    def estimate_cost(self, prompt: str) -> float:
        return self.cost_for(count_tokens(prompt), self.estimate_output_tokens(prompt))

    def complete(self, prompt: str) -> tuple[str, int, int, float]:
        """Return (response, input_tokens, output_tokens, latency_ms)."""
        self.calls += 1
        if self.always_fail:
            raise ProviderError(f"{self.name}: forced failure (always_fail)")
        if self.fail_next_n > 0:
            self.fail_next_n -= 1
            raise ProviderError(f"{self.name}: forced failure (fail_next_n)")
        if self._rng.random() < self.failure_rate:
            raise ProviderError(f"{self.name}: simulated failure (seeded RNG)")
        output_tokens = self.estimate_output_tokens(prompt)
        words = (f"[{self.name}] response to: " + " ".join(prompt.split())).split()
        # Pad or trim deterministically to the promised output length.
        while len(words) < output_tokens:
            words.append("token")
        response = " ".join(words[:output_tokens])
        return response, count_tokens(prompt), output_tokens, self.simulated_latency_ms(prompt)

    def reset(self) -> None:
        self._rng = random.Random(self.seed)
        self.calls = 0
        self.fail_next_n = 0


def default_providers() -> list[MockProvider]:
    """Three mock providers with distinct cost / latency / quality profiles."""
    return [
        MockProvider(
            name="mock-mini",
            cost_per_1k_tokens=0.002,
            quality=0.72,
            base_latency_ms=20.0,
            latency_jitter_ms=10.0,
            failure_rate=0.02,
            seed=11,
        ),
        MockProvider(
            name="mock-standard",
            cost_per_1k_tokens=0.008,
            quality=0.88,
            base_latency_ms=45.0,
            latency_jitter_ms=20.0,
            failure_rate=0.01,
            seed=22,
        ),
        MockProvider(
            name="mock-premium",
            cost_per_1k_tokens=0.030,
            quality=0.97,
            base_latency_ms=90.0,
            latency_jitter_ms=35.0,
            failure_rate=0.005,
            seed=33,
        ),
    ]


class ProviderRegistry:
    def __init__(self, providers: list[MockProvider] | None = None) -> None:
        self._providers: dict[str, MockProvider] = {}
        for provider in providers if providers is not None else default_providers():
            self.register(provider)

    def register(self, provider: MockProvider) -> None:
        if provider.name in self._providers:
            raise ValueError(f"duplicate provider name: {provider.name}")
        self._providers[provider.name] = provider

    def get(self, name: str) -> MockProvider:
        try:
            return self._providers[name]
        except KeyError:
            raise KeyError(f"unknown provider: {name}") from None

    def all(self) -> list[MockProvider]:
        return list(self._providers.values())

    def by_cost(self) -> list[MockProvider]:
        return sorted(self._providers.values(), key=lambda p: (p.cost_per_1k_tokens, p.base_latency_ms, p.name))

    def __len__(self) -> int:
        return len(self._providers)
