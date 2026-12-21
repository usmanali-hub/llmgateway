"""Gateway orchestration: cache -> route -> budget -> rate limit -> provider.

Every request produces a structured ``RequestRecord``, including failed
requests: failures raise ``GatewayError`` carrying the record, and the
record is also appended to ``gateway.records``.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from .cache import ResponseCache
from .cost import CostTracker
from .providers import MockProvider, ProviderError, ProviderRegistry, count_tokens
from .rate_limiter import TokenBucket
from .router import NoEligibleProviderError, Router

CACHE_HIT_LATENCY_MS = 1.0  # simulated, stated plainly in the README


@dataclass
class RequestRecord:
    request_id: int
    prompt: str
    response: str | None
    provider: str | None
    cache_hit: bool
    cache_type: str  # "exact" | "normalized" | "none"
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    retries: int
    attempts: int
    success: bool
    quality_floor: float
    provider_quality: float | None
    downgraded: bool = False
    rate_limited_providers: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict:
        data = asdict(self)
        data["total_tokens"] = self.total_tokens
        data["cost_usd"] = round(self.cost_usd, 6)
        data["latency_ms"] = round(self.latency_ms, 3)
        return data


class GatewayError(Exception):
    """Base for gateway failures; always carries the request record."""

    def __init__(self, message: str, record: RequestRecord) -> None:
        super().__init__(message)
        self.record = record


class AllProvidersFailedError(GatewayError):
    pass


class BudgetRejectedError(GatewayError):
    """The budget cap rejected the request (record attached)."""


class RateLimitedError(GatewayError):
    """Every eligible provider was rate limited (record attached)."""


class Gateway:
    def __init__(
        self,
        providers: list[MockProvider] | None = None,
        *,
        cache_ttl_seconds: float = 300.0,
        cache_max_entries: int = 1000,
        cache_enabled: bool = True,
        budget_usd: float | None = None,
        budget_mode: str = "reject",  # "reject" | "downgrade"
        retries_per_provider: int = 1,
        max_providers_to_try: int = 3,
        rate_limits: dict[str, tuple[float, float]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if budget_mode not in ("reject", "downgrade"):
            raise ValueError("budget_mode must be 'reject' or 'downgrade'")
        if retries_per_provider < 0:
            raise ValueError("retries_per_provider must be >= 0")
        if max_providers_to_try <= 0:
            raise ValueError("max_providers_to_try must be > 0")
        self.registry = ProviderRegistry(providers)
        self.router = Router(self.registry)
        self.cache = ResponseCache(ttl_seconds=cache_ttl_seconds, max_entries=cache_max_entries, clock=clock)
        self.cache_enabled = cache_enabled
        self.costs = CostTracker(budget_usd=budget_usd)
        self.budget_mode = budget_mode
        self.retries_per_provider = retries_per_provider
        self.max_providers_to_try = max_providers_to_try
        self._clock = clock
        self.records: list[RequestRecord] = []
        self._next_id = 1
        self.rate_limiters: dict[str, TokenBucket] = {}
        for name, (capacity, refill) in (rate_limits or {}).items():
            self.registry.get(name)  # fail fast on a typo'd provider name
            self.rate_limiters[name] = TokenBucket(capacity, refill, clock=clock)

    # -- internals ---------------------------------------------------------

    def _new_record(self, prompt: str, quality_floor: float) -> RequestRecord:
        record = RequestRecord(
            request_id=self._next_id,
            prompt=prompt,
            response=None,
            provider=None,
            cache_hit=False,
            cache_type="none",
            input_tokens=count_tokens(prompt),
            output_tokens=0,
            cost_usd=0.0,
            latency_ms=0.0,
            retries=0,
            attempts=0,
            success=False,
            quality_floor=quality_floor,
            provider_quality=None,
        )
        self._next_id += 1
        return record

    def _finish(self, record: RequestRecord) -> RequestRecord:
        record.retries = max(0, record.attempts - 1) if record.attempts else 0
        self.records.append(record)
        return record

    def _fail(self, record: RequestRecord, exc: type[GatewayError], message: str) -> GatewayError:
        record.error = message
        self._finish(record)
        return exc(message, record)

    def _budget_filtered_ranking(
        self, ranked: list[MockProvider], prompt: str, record: RequestRecord
    ) -> list[MockProvider]:
        """Apply the budget cap to the ranked provider list.

        reject mode: if even the cheapest eligible provider would exceed
        the budget, raise BudgetExceededError.
        downgrade mode: if the cheapest eligible provider would exceed
        the budget, fall back to cheaper providers below the quality
        floor (marked ``downgraded``); if the cheapest provider overall
        still exceeds the budget, raise BudgetExceededError.
        """
        if self.costs.budget_usd is None:
            return ranked
        cheapest_eligible = ranked[0]
        if not self.costs.would_exceed(cheapest_eligible.estimate_cost(prompt)):
            return ranked
        if self.budget_mode == "reject":
            raise self._fail(
                record,
                BudgetRejectedError,
                f"budget exceeded: remaining ${self.costs.remaining_budget():.6f}, "
                f"cheapest eligible ({cheapest_eligible.name}) would cost "
                f"${cheapest_eligible.estimate_cost(prompt):.6f}",
            )
        # downgrade mode
        cheaper = [p for p in self.registry.by_cost() if p.cost_per_1k_tokens < cheapest_eligible.cost_per_1k_tokens]
        affordable = [p for p in cheaper if not self.costs.would_exceed(p.estimate_cost(prompt))]
        if not affordable:
            raise self._fail(
                record,
                BudgetRejectedError,
                f"budget exceeded and no cheaper provider is affordable: "
                f"remaining ${self.costs.remaining_budget():.6f}",
            )
        record.downgraded = True
        return affordable

    # -- public API --------------------------------------------------------

    def complete(self, prompt: str, quality_floor: float = 0.0) -> RequestRecord:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        record = self._new_record(prompt, quality_floor)

        if self.cache_enabled:
            lookup = self.cache.get(prompt, quality_floor)
            if lookup.entry is not None:
                entry = lookup.entry
                record.response = entry.response
                record.provider = entry.provider_name
                record.cache_hit = True
                record.cache_type = lookup.kind
                record.input_tokens = entry.input_tokens
                record.output_tokens = entry.output_tokens
                record.cost_usd = 0.0
                record.latency_ms = CACHE_HIT_LATENCY_MS
                record.success = True
                record.provider_quality = entry.provider_quality
                self.costs.record_cache_hit()
                return self._finish(record)

        try:
            ranked = self.router.rank(quality_floor)
        except NoEligibleProviderError as exc:
            raise self._fail(record, GatewayError, str(exc)) from exc

        ranked = self._budget_filtered_ranking(ranked, prompt, record)
        ranked = ranked[: self.max_providers_to_try]

        errors: list[str] = []
        for provider in ranked:
            bucket = self.rate_limiters.get(provider.name)
            if bucket is not None and not bucket.try_acquire():
                record.rate_limited_providers.append(provider.name)
                errors.append(f"{provider.name}: rate limited")
                continue
            for _ in range(self.retries_per_provider + 1):
                record.attempts += 1
                try:
                    response, in_tok, out_tok, latency = provider.complete(prompt)
                except ProviderError as exc:
                    errors.append(str(exc))
                    continue
                cost = provider.cost_for(in_tok, out_tok)
                if self.costs.would_exceed(cost):
                    # Pre-check used the same deterministic estimate, so this
                    # only fires if a provider's actual cost differs from its
                    # estimate. Reject rather than overspend silently.
                    raise self._fail(
                        record,
                        BudgetRejectedError,
                        f"budget exceeded by actual cost ${cost:.6f} from {provider.name}",
                    )
                record.response = response
                record.provider = provider.name
                record.input_tokens = in_tok
                record.output_tokens = out_tok
                record.cost_usd = cost
                record.latency_ms = latency
                record.success = True
                record.provider_quality = provider.quality
                self.costs.record(provider.name, in_tok, out_tok, cost)
                if self.cache_enabled:
                    self.cache.put(prompt, response, provider.name, provider.quality, in_tok, out_tok)
                return self._finish(record)

        if record.rate_limited_providers and record.attempts == 0:
            raise self._fail(
                record,
                RateLimitedError,
                f"all eligible providers rate limited: {', '.join(record.rate_limited_providers)}",
            )
        raise self._fail(
            record,
            AllProvidersFailedError,
            f"all providers failed after {record.attempts} attempt(s): " + "; ".join(errors),
        )

    def stats(self) -> dict:
        successes = sum(1 for r in self.records if r.success)
        return {
            "requests": len(self.records),
            "successes": successes,
            "failures": len(self.records) - successes,
            "failure_rate": ((len(self.records) - successes) / len(self.records)) if self.records else 0.0,
            "cache": self.cache.stats(),
            "costs": self.costs.stats(),
        }
