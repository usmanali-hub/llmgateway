"""Exact-match and normalized response cache with TTL and LRU eviction."""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable


def normalize(prompt: str) -> str:
    """Case/whitespace normalization: casefold, collapse whitespace, strip."""
    return " ".join(prompt.casefold().split())


@dataclass
class CacheEntry:
    prompt: str
    response: str
    provider_name: str
    provider_quality: float
    input_tokens: int
    output_tokens: int
    stored_at: float


@dataclass
class CacheLookup:
    entry: CacheEntry | None
    kind: str  # "exact" | "normalized" | "miss"


class ResponseCache:
    """Two lookup tiers over one store.

    Exact tier keys on the raw prompt string. Normalized tier keys on
    ``normalize(prompt)``. An entry only serves a request whose quality
    floor is at or below the quality of the provider that produced it,
    so a cheap cached answer never silently serves a high-floor request.
    """

    def __init__(
        self,
        ttl_seconds: float = 300.0,
        max_entries: int = 1000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        if max_entries <= 0:
            raise ValueError("max_entries must be > 0")
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._clock = clock
        self._exact: OrderedDict[str, CacheEntry] = OrderedDict()
        self._normalized: OrderedDict[str, str] = OrderedDict()  # normalized -> exact key
        self.hits_exact = 0
        self.hits_normalized = 0
        self.misses = 0
        self.expirations = 0
        self.evictions = 0
        self.quality_rejections = 0

    def _expired(self, entry: CacheEntry) -> bool:
        return (self._clock() - entry.stored_at) > self.ttl_seconds

    def _drop(self, exact_key: str) -> None:
        entry = self._exact.pop(exact_key, None)
        if entry is not None:
            nkey = normalize(entry.prompt)
            if self._normalized.get(nkey) == exact_key:
                del self._normalized[nkey]

    def _usable(self, entry: CacheEntry, quality_floor: float) -> bool:
        if self._expired(entry):
            self.expirations += 1
            self._drop(entry.prompt)
            return False
        if entry.provider_quality < quality_floor:
            self.quality_rejections += 1
            return False
        return True

    def get(self, prompt: str, quality_floor: float = 0.0) -> CacheLookup:
        entry = self._exact.get(prompt)
        if entry is not None:
            if self._usable(entry, quality_floor):
                self._exact.move_to_end(prompt)
                self.hits_exact += 1
                return CacheLookup(entry, "exact")
            # Expired entries were dropped inside _usable; a quality
            # rejection leaves the entry for lower-floor requests. Either
            # way this request is a miss, but a normalized sibling might
            # still serve it, so fall through to the normalized tier.
            if self._exact.get(prompt) is entry:
                pass  # quality rejection: keep entry, try normalized tier
        nkey = normalize(prompt)
        exact_key = self._normalized.get(nkey)
        if exact_key is not None and exact_key != prompt:
            nentry = self._exact.get(exact_key)
            if nentry is not None and self._usable(nentry, quality_floor):
                self._exact.move_to_end(exact_key)
                self.hits_normalized += 1
                return CacheLookup(nentry, "normalized")
        self.misses += 1
        return CacheLookup(None, "miss")

    def put(
        self,
        prompt: str,
        response: str,
        provider_name: str,
        provider_quality: float,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        entry = CacheEntry(
            prompt=prompt,
            response=response,
            provider_name=provider_name,
            provider_quality=provider_quality,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            stored_at=self._clock(),
        )
        self._exact[prompt] = entry
        self._exact.move_to_end(prompt)
        self._normalized[normalize(prompt)] = prompt
        while len(self._exact) > self.max_entries:
            oldest_key, _ = self._exact.popitem(last=False)
            self.evictions += 1
            nkey = normalize(oldest_key)
            if self._normalized.get(nkey) == oldest_key:
                del self._normalized[nkey]

    def stats(self) -> dict:
        total = self.hits_exact + self.hits_normalized + self.misses
        hits = self.hits_exact + self.hits_normalized
        return {
            "hits_exact": self.hits_exact,
            "hits_normalized": self.hits_normalized,
            "misses": self.misses,
            "expirations": self.expirations,
            "evictions": self.evictions,
            "quality_rejections": self.quality_rejections,
            "entries": len(self._exact),
            "hit_rate": (hits / total) if total else 0.0,
        }
