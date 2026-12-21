"""Token-bucket rate limiter, one bucket per provider."""
from __future__ import annotations

import time
from typing import Callable


class RateLimitExceededError(Exception):
    """Every eligible provider is rate limited."""


class TokenBucket:
    """Classic token bucket with an injectable clock for tests."""

    def __init__(
        self,
        capacity: float,
        refill_per_second: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        if refill_per_second < 0:
            raise ValueError("refill_per_second must be >= 0")
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self._clock = clock
        self._tokens = float(capacity)
        self._last_refill = clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_per_second)
        self._last_refill = now

    def available(self) -> float:
        self._refill()
        return self._tokens

    def try_acquire(self, tokens: float = 1.0) -> bool:
        if tokens <= 0:
            raise ValueError("tokens must be > 0")
        self._refill()
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True
        return False

    def wait_seconds(self, tokens: float = 1.0) -> float:
        """Seconds until ``tokens`` would be available (0 if already)."""
        self._refill()
        if self._tokens >= tokens:
            return 0.0
        if self.refill_per_second <= 0:
            return float("inf")
        return (tokens - self._tokens) / self.refill_per_second
