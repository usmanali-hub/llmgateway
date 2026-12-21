import pytest

from llmgateway.cache import ResponseCache, normalize


def test_normalize_case_and_whitespace():
    assert normalize("  Hello   WORLD  ") == "hello world"
    assert normalize("a\tb\nc") == "a b c"


def test_exact_hit_and_miss_stats(clock):
    cache = ResponseCache(ttl_seconds=60, clock=clock)
    assert cache.get("hello world").kind == "miss"
    cache.put("hello world", "resp", "mock-mini", 0.72, 2, 10)
    hit = cache.get("hello world")
    assert hit.kind == "exact"
    assert hit.entry.response == "resp"
    stats = cache.stats()
    assert stats["hits_exact"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == pytest.approx(0.5)


def test_normalized_hit_on_case_and_whitespace_variant(clock):
    cache = ResponseCache(ttl_seconds=60, clock=clock)
    cache.put("Hello World", "resp", "mock-mini", 0.72, 2, 10)
    hit = cache.get("  hello   WORLD ")
    assert hit.kind == "normalized"
    assert cache.stats()["hits_normalized"] == 1


def test_ttl_expiry(clock):
    cache = ResponseCache(ttl_seconds=30, clock=clock)
    cache.put("hello world", "resp", "mock-mini", 0.72, 2, 10)
    clock.advance(29)
    assert cache.get("hello world").kind == "exact"
    clock.advance(2)  # 31s after store: expired
    assert cache.get("hello world").kind == "miss"
    assert cache.stats()["expirations"] == 1


def test_quality_floor_blocks_low_quality_cached_entry(clock):
    cache = ResponseCache(ttl_seconds=60, clock=clock)
    cache.put("hello world", "cheap resp", "mock-mini", 0.72, 2, 10)
    # A 0.90 floor must not be served the 0.72-quality cached answer.
    assert cache.get("hello world", quality_floor=0.90).kind == "miss"
    assert cache.stats()["quality_rejections"] >= 1
    # A lower floor still gets the hit.
    assert cache.get("hello world", quality_floor=0.50).kind == "exact"


def test_lru_eviction(clock):
    cache = ResponseCache(ttl_seconds=600, max_entries=2, clock=clock)
    cache.put("prompt one", "r1", "mock-mini", 0.72, 2, 10)
    cache.put("prompt two", "r2", "mock-mini", 0.72, 2, 10)
    cache.get("prompt one")  # touch: prompt two becomes least recent
    cache.put("prompt three", "r3", "mock-mini", 0.72, 2, 10)
    assert cache.stats()["evictions"] == 1
    assert cache.get("prompt two").kind == "miss"
    assert cache.get("prompt one").kind == "exact"
    assert cache.get("prompt three").kind == "exact"


def test_cache_rejects_invalid_config():
    with pytest.raises(ValueError):
        ResponseCache(ttl_seconds=0)
    with pytest.raises(ValueError):
        ResponseCache(max_entries=0)
