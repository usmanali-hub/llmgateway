"""Routing: cheapest provider meeting a quality floor, ranked for fallback."""
from __future__ import annotations

from .providers import MockProvider, ProviderRegistry


class NoEligibleProviderError(Exception):
    """No registered provider meets the requested quality floor."""


class Router:
    def __init__(self, registry: ProviderRegistry) -> None:
        self.registry = registry

    def rank(self, quality_floor: float = 0.0) -> list[MockProvider]:
        """Eligible providers, cheapest first (latency, then name, break ties)."""
        if not 0.0 <= quality_floor <= 1.0:
            raise ValueError("quality_floor must be in [0, 1]")
        eligible = [p for p in self.registry.all() if p.quality >= quality_floor]
        if not eligible:
            raise NoEligibleProviderError(
                f"no provider meets quality floor {quality_floor:.2f} "
                f"(best available quality: {max(p.quality for p in self.registry.all()):.2f})"
            )
        return sorted(eligible, key=lambda p: (p.cost_per_1k_tokens, p.base_latency_ms, p.name))

    def select(self, quality_floor: float = 0.0) -> MockProvider:
        return self.rank(quality_floor)[0]

    def cheapest_overall(self) -> MockProvider:
        return self.registry.by_cost()[0]
