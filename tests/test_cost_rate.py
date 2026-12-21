import pytest

from llmgateway.cost import CostTracker
from llmgateway.rate_limiter import TokenBucket


def test_cost_tracker_math_and_aggregates():
    tracker = CostTracker()
    tracker.record("mock-standard", 100, 50, 0.0012)
    tracker.record("mock-standard", 200, 50, 0.002)
    tracker.record("mock-mini", 10, 10, 0.00004)
    stats = tracker.stats()
    assert stats["total_cost_usd"] == pytest.approx(0.00324)
    assert stats["total_tokens"] == 420
    assert stats["billable_requests"] == 3
    assert stats["per_provider"]["mock-standard"]["requests"] == 2
    assert stats["per_provider"]["mock-standard"]["cost_usd"] == pytest.approx(0.0032)


def test_budget_would_exceed_and_remaining():
    tracker = CostTracker(budget_usd=0.01)
    assert tracker.remaining_budget() == pytest.approx(0.01)
    assert not tracker.would_exceed(0.009)
    tracker.record("mock-mini", 1000, 0, 0.008)
    assert tracker.remaining_budget() == pytest.approx(0.002)
    assert tracker.would_exceed(0.003)
    assert not tracker.would_exceed(0.002)


def test_no_budget_never_exceeds():
    tracker = CostTracker(budget_usd=None)
    assert tracker.remaining_budget() is None
    assert not tracker.would_exceed(10**9)


def test_token_bucket_acquire_until_empty(clock):
    bucket = TokenBucket(capacity=3, refill_per_second=0.0, clock=clock)
    assert bucket.try_acquire()
    assert bucket.try_acquire()
    assert bucket.try_acquire()
    assert not bucket.try_acquire()
    assert bucket.available() == 0.0


def test_token_bucket_refills_with_time(clock):
    bucket = TokenBucket(capacity=2, refill_per_second=1.0, clock=clock)
    assert bucket.try_acquire()
    assert bucket.try_acquire()
    assert not bucket.try_acquire()
    assert bucket.wait_seconds() == pytest.approx(1.0)
    clock.advance(1.5)
    assert bucket.available() == pytest.approx(1.5)
    assert bucket.try_acquire()
    clock.advance(100)  # refill is capped at capacity
    assert bucket.available() == pytest.approx(2.0)


def test_token_bucket_wait_infinite_without_refill(clock):
    bucket = TokenBucket(capacity=1, refill_per_second=0.0, clock=clock)
    assert bucket.try_acquire()
    assert bucket.wait_seconds() == float("inf")


def test_token_bucket_rejects_invalid_config(clock):
    with pytest.raises(ValueError):
        TokenBucket(capacity=0, refill_per_second=1.0, clock=clock)
    bucket = TokenBucket(capacity=1, refill_per_second=1.0, clock=clock)
    with pytest.raises(ValueError):
        bucket.try_acquire(0)
