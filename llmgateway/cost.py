"""Per-request and aggregate cost accounting with a budget cap."""
from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceededError(Exception):
    """The budget cap rejected a request."""


@dataclass
class ProviderTotals:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class CostTracker:
    budget_usd: float | None = None
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    billable_requests: int = 0
    cache_hits: int = 0
    per_provider: dict[str, ProviderTotals] = field(default_factory=dict)

    def remaining_budget(self) -> float | None:
        if self.budget_usd is None:
            return None
        return self.budget_usd - self.total_cost_usd

    def would_exceed(self, estimated_cost: float) -> bool:
        if self.budget_usd is None:
            return False
        return (self.total_cost_usd + estimated_cost) > self.budget_usd

    def record(self, provider_name: str, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        totals = self.per_provider.setdefault(provider_name, ProviderTotals())
        totals.requests += 1
        totals.input_tokens += input_tokens
        totals.output_tokens += output_tokens
        totals.cost_usd += cost_usd
        self.total_cost_usd += cost_usd
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.billable_requests += 1

    def record_cache_hit(self) -> None:
        self.cache_hits += 1

    def stats(self) -> dict:
        return {
            "total_cost_usd": round(self.total_cost_usd, 6),
            "budget_usd": self.budget_usd,
            "remaining_budget_usd": (
                round(self.remaining_budget(), 6) if self.budget_usd is not None else None
            ),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "billable_requests": self.billable_requests,
            "cache_hits": self.cache_hits,
            "per_provider": {
                name: {
                    "requests": t.requests,
                    "input_tokens": t.input_tokens,
                    "output_tokens": t.output_tokens,
                    "cost_usd": round(t.cost_usd, 6),
                }
                for name, t in sorted(self.per_provider.items())
            },
        }
