"""Tests for RateLimiter."""

import asyncio
from datetime import datetime
from uuid import uuid4

import pytest
import fakeredis.aioredis
from redis.exceptions import WatchError

from synap.cloud.application.ingestion.rate_limiter import RateLimiter, RateLimitResult


class TestRateLimiter:
    """Tests for RateLimiter."""

    @pytest.fixture
    async def redis(self):
        """Create fake Redis client."""
        return fakeredis.aioredis.FakeRedis()

    @pytest.fixture
    def rate_limiter(self, redis):
        """Create rate limiter with test limits."""
        return RateLimiter(
            redis=redis,
            requests_per_minute=10,
            requests_per_day=100,
        )

    @pytest.mark.asyncio
    async def test_check_allows_first_request(self, rate_limiter):
        """Test first request is allowed."""
        client_id = uuid4()
        instance_id = uuid4()
        
        result = await rate_limiter.check(client_id, instance_id)
        
        assert result.allowed
        assert result.remaining_minute == 9
        assert result.remaining_day == 99
        assert result.retry_after is None

    @pytest.mark.asyncio
    async def test_check_increments_counters(self, rate_limiter):
        """Test multiple requests increment counters."""
        client_id = uuid4()
        instance_id = uuid4()
        
        # Make 3 requests
        for i in range(3):
            result = await rate_limiter.check(client_id, instance_id)
            assert result.allowed
            assert result.remaining_minute == 10 - i - 1
            assert result.remaining_day == 100 - i - 1

    @pytest.mark.asyncio
    async def test_check_blocks_after_minute_limit(self, rate_limiter):
        """Test requests blocked after minute limit reached."""
        client_id = uuid4()
        instance_id = uuid4()
        
        # Use up minute limit
        for _ in range(10):
            result = await rate_limiter.check(client_id, instance_id)
            assert result.allowed
        
        # Next request should be blocked
        result = await rate_limiter.check(client_id, instance_id)
        assert not result.allowed
        assert result.remaining_minute == 0
        assert result.retry_after is not None
        assert result.retry_after <= 60

    @pytest.mark.asyncio
    async def test_check_blocks_after_day_limit(self, rate_limiter, redis):
        """Test requests blocked after day limit reached."""
        client_id = uuid4()
        instance_id = uuid4()
        
        # Manually set day count to limit
        day_key = f"ratelimit:{client_id}:day:{datetime.utcnow().strftime('%Y%m%d')}"
        await redis.set(day_key, "100")
        
        result = await rate_limiter.check(client_id, instance_id)
        assert not result.allowed
        assert result.remaining_day == 0
        assert result.retry_after is not None

    @pytest.mark.asyncio
    async def test_check_batch_allows_within_limit(self, rate_limiter):
        """Test batch check allows when within both limits."""
        client_id = uuid4()

        result = await rate_limiter.check_batch(client_id, count=5)
        assert result.allowed
        assert result.remaining_minute == 5
        assert result.remaining_day == 95

    @pytest.mark.asyncio
    async def test_check_batch_blocks_exceeding_limit(self, rate_limiter):
        """Test batch check blocks when exceeding limit."""
        client_id = uuid4()

        result = await rate_limiter.check_batch(client_id, count=150)
        assert not result.allowed
        # An oversize batch can never fit any window, so there is no retry
        # hint: the route answers 413 instead of a retryable 429.
        assert result.oversize
        assert result.retry_after is None

    @pytest.mark.asyncio
    async def test_check_batch_consumes_minute_and_day_counters(self, rate_limiter, redis):
        """Test an allowed batch spends its budget on both counters.

        The batch route skips the per-document check, so this is the only
        place the batch's documents are counted; before the fix a client
        could send its whole day as one batch and never be paced (issue #24).
        """
        client_id = uuid4()

        result = await rate_limiter.check_batch(client_id, count=3)
        assert result.allowed

        minute_key = f"ratelimit:{client_id}:minute:{datetime.utcnow().strftime('%Y%m%d%H%M')}"
        day_key = f"ratelimit:{client_id}:day:{datetime.utcnow().strftime('%Y%m%d')}"
        assert int(await redis.get(minute_key)) == 3
        assert int(await redis.get(day_key)) == 3

        # The spent budget is enforced on the next batch: 3 + 9 > 10 per minute.
        result = await rate_limiter.check_batch(client_id, count=9)
        assert not result.allowed
        assert result.remaining_minute == 7
        assert result.retry_after is not None

    @pytest.mark.asyncio
    async def test_check_batch_blocks_at_minute_limit(self, rate_limiter, redis):
        """Test a batch is paced by the per-minute burst limit."""
        client_id = uuid4()

        minute_key = f"ratelimit:{client_id}:minute:{datetime.utcnow().strftime('%Y%m%d%H%M')}"
        await redis.set(minute_key, "8")

        result = await rate_limiter.check_batch(client_id, count=3)
        assert not result.allowed
        assert result.remaining_minute == 2
        assert result.retry_after is not None
        assert result.retry_after <= 60

    @pytest.mark.asyncio
    async def test_check_batch_blocks_at_day_limit(self, rate_limiter, redis):
        """Test a batch is paced by the daily quota."""
        client_id = uuid4()

        day_key = f"ratelimit:{client_id}:day:{datetime.utcnow().strftime('%Y%m%d')}"
        await redis.set(day_key, "98")

        result = await rate_limiter.check_batch(client_id, count=3)
        assert not result.allowed
        assert result.remaining_day == 2
        assert result.retry_after is not None

    @pytest.mark.asyncio
    async def test_concurrent_batches_never_overshoot_the_minute_limit(
        self, rate_limiter, redis
    ):
        """Concurrent batches cannot all spend against the same stale counts.

        The check and the spend used to be separate operations, so batches
        arriving together all read the same counts, all passed the check and
        all incremented — the counter overshot the limit by up to every
        concurrent batch's size. Against a 10/minute limit, ten concurrent
        batches of 3 must admit at most 3 batches (9 slots), never all ten
        (30 slots)."""
        client_id = uuid4()
        results = await asyncio.gather(
            *(rate_limiter.check_batch(client_id, count=3) for _ in range(10))
        )

        allowed = [r for r in results if r.allowed]
        assert 0 < len(allowed) <= 3

        minute_key = (
            f"ratelimit:{client_id}:minute:"
            f"{datetime.utcnow().strftime('%Y%m%d%H%M')}"
        )
        spent = int(await redis.get(minute_key) or 0)
        assert spent == len(allowed) * 3
        assert spent <= 10

    @pytest.mark.asyncio
    async def test_concurrent_batches_never_overshoot_the_day_limit(
        self, redis
    ):
        """Same atomicity guarantee on the daily counter."""
        rate_limiter = RateLimiter(
            redis=redis, requests_per_minute=1000, requests_per_day=10,
        )
        client_id = uuid4()

        results = await asyncio.gather(
            *(rate_limiter.check_batch(client_id, count=4) for _ in range(8))
        )

        allowed = [r for r in results if r.allowed]
        assert 0 < len(allowed) <= 2

        day_key = (
            f"ratelimit:{client_id}:day:"
            f"{datetime.utcnow().strftime('%Y%m%d')}"
        )
        spent = int(await redis.get(day_key) or 0)
        assert spent == len(allowed) * 4
        assert spent <= 10

    @pytest.mark.asyncio
    async def test_batch_retry_after_conflict_spends_fresh_counts(
        self, rate_limiter, redis
    ):
        """A batch whose first transaction is aborted by a concurrent spend
        retries against the fresh counts instead of spending twice."""
        client_id = uuid4()

        first, second = await asyncio.gather(
            rate_limiter.check_batch(client_id, count=3),
            rate_limiter.check_batch(client_id, count=3),
        )

        # Both were admitted against a 10/minute limit (3 + 3 <= 10), and
        # the counter reflects exactly the two spends — no lost and no
        # doubled increment from the aborted transaction.
        assert first.allowed and second.allowed
        minute_key = (
            f"ratelimit:{client_id}:minute:"
            f"{datetime.utcnow().strftime('%Y%m%d%H%M')}"
        )
        assert int(await redis.get(minute_key)) == 6

        # A third batch of 5 would now exceed the minute limit and is paced
        # on the true, post-both-spends counts.
        third = await rate_limiter.check_batch(client_id, count=5)
        assert not third.allowed
        assert third.remaining_minute == 4

    @pytest.mark.asyncio
    async def test_oversize_batch_is_refused_deterministically(
        self, rate_limiter, redis
    ):
        """A batch larger than the whole per-minute budget can never fit in
        any window, so it is refused up front instead of spinning the
        transaction loop — the client must split it."""
        client_id = uuid4()

        result = await rate_limiter.check_batch(client_id, count=150)
        assert not result.allowed
        assert result.oversize
        assert result.retry_after is None

        # The refusal spent nothing.
        minute_key = (
            f"ratelimit:{client_id}:minute:"
            f"{datetime.utcnow().strftime('%Y%m%d%H%M')}"
        )
        assert int(await redis.get(minute_key) or 0) == 0

    @pytest.mark.asyncio
    async def test_watch_conflict_retries_and_spends_once(self, redis):
        """A WATCH conflict (redis raises WatchError on the aborted EXEC)
        is caught and retried: the batch is admitted on the second attempt
        and its budget is spent exactly once."""
        class _ConflictOnce:
            """First pipeline's EXEC aborts, later pipelines pass through."""

            def __init__(self, inner):
                self._inner = inner
                self._conflicted = False

            def pipeline(self):
                pipe = self._inner.pipeline()
                if not self._conflicted:
                    self._conflicted = True

                    async def _abort(*args, **kwargs):
                        raise WatchError("watch keys changed")

                    pipe.execute = _abort
                return pipe

            def __getattr__(self, name):
                return getattr(self._inner, name)

        rate_limiter = RateLimiter(
            redis=_ConflictOnce(redis),
            requests_per_minute=10,
            requests_per_day=100,
        )
        client_id = uuid4()

        result = await rate_limiter.check_batch(client_id, count=3)
        assert result.allowed

        minute_key = (
            f"ratelimit:{client_id}:minute:"
            f"{datetime.utcnow().strftime('%Y%m%d%H%M')}"
        )
        day_key = (
            f"ratelimit:{client_id}:day:"
            f"{datetime.utcnow().strftime('%Y%m%d')}"
        )
        # The aborted transaction spent nothing; the retry spent exactly once.
        assert int(await redis.get(minute_key)) == 3
        assert int(await redis.get(day_key)) == 3

    @pytest.mark.asyncio
    async def test_persistent_conflict_denies_instead_of_raising(self, redis):
        """When contention never resolves, the caller gets the same denied
        shape as any other rejection (mapped to a 429 upstream), not a bare
        exception."""
        class _ConflictAlways:
            """Every pipeline's EXEC aborts."""

            def __init__(self, inner):
                self._inner = inner

            def pipeline(self):
                pipe = self._inner.pipeline()

                async def _abort(*args, **kwargs):
                    raise WatchError("watch keys changed")

                pipe.execute = _abort
                return pipe

            def __getattr__(self, name):
                return getattr(self._inner, name)

        rate_limiter = RateLimiter(
            redis=_ConflictAlways(redis),
            requests_per_minute=10,
            requests_per_day=100,
        )
        client_id = uuid4()

        result = await rate_limiter.check_batch(client_id, count=3)
        assert not result.allowed
        assert result.retry_after is not None

        # Nothing was spent by any of the aborted attempts.
        minute_key = (
            f"ratelimit:{client_id}:minute:"
            f"{datetime.utcnow().strftime('%Y%m%d%H%M')}"
        )
        assert int(await redis.get(minute_key) or 0) == 0

    @pytest.mark.asyncio
    async def test_rate_limit_per_client(self, rate_limiter):
        """Test rate limits are per-client."""
        client1 = uuid4()
        client2 = uuid4()
        instance_id = uuid4()
        
        # Use up client1's minute limit
        for _ in range(10):
            result = await rate_limiter.check(client1, instance_id)
            assert result.allowed
        
        # client1 should be blocked
        result = await rate_limiter.check(client1, instance_id)
        assert not result.allowed
        
        # client2 should still be allowed
        result = await rate_limiter.check(client2, instance_id)
        assert result.allowed

    @pytest.mark.asyncio
    async def test_rate_limit_result_structure(self, rate_limiter):
        """Test RateLimitResult structure."""
        result = await rate_limiter.check(uuid4(), uuid4())
        
        assert isinstance(result, RateLimitResult)
        assert isinstance(result.allowed, bool)
        assert isinstance(result.remaining_minute, int)
        assert isinstance(result.remaining_day, int)
