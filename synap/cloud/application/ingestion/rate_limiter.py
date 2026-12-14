"""Rate limiting for ingestion requests."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import WatchError


@dataclass
class RateLimitResult:
    """Result of rate limit check."""
    allowed: bool
    remaining_minute: int
    remaining_day: int
    retry_after: Optional[int] = None  # Seconds
    # True when the request can never fit the limit in any window (an
    # oversize batch). The caller must not answer it with a retryable 429:
    # no amount of waiting helps, and an SDK that retries on 429 would loop
    # forever. The route answers 413 with the limit in the detail instead.
    oversize: bool = False


#: Named so callers can reason about the ceiling instead of rediscovering it
#: from a 429. A migration needs them up front: it is the one workload that
#: arrives as a whole account at once, so it must be paced to these and must
#: be able to tell the customer how long that will take.
DEFAULT_REQUESTS_PER_MINUTE = 100
DEFAULT_REQUESTS_PER_DAY = 10000


class RateLimiter:
    """
    Rate limiter using Redis for distributed rate limiting.
    
    Implements two limits per client:
    - Per-minute (burst protection)
    - Per-day (quota)
    """

    def __init__(
        self,
        redis: Redis,
        requests_per_minute: int = DEFAULT_REQUESTS_PER_MINUTE,
        requests_per_day: int = DEFAULT_REQUESTS_PER_DAY,
    ):
        """Initialize rate limiter.
        
        Args:
            redis: Async Redis client
            requests_per_minute: Maximum requests per minute
            requests_per_day: Maximum requests per day
        """
        self._redis = redis
        self._per_minute = requests_per_minute
        self._per_day = requests_per_day

    async def check(
        self,
        client_id: UUID,
        instance_id: UUID,
    ) -> RateLimitResult:
        """Check if request is allowed.
        
        Args:
            client_id: Client UUID
            instance_id: Instance UUID
            
        Returns:
            RateLimitResult with allowed flag and retry_after if denied
        """
        minute_key = f"ratelimit:{client_id}:minute:{self._current_minute()}"
        day_key = f"ratelimit:{client_id}:day:{self._current_day()}"

        # Get current counts
        minute_count = int(await self._redis.get(minute_key) or 0)
        day_count = int(await self._redis.get(day_key) or 0)

        # Check minute limit
        if minute_count >= self._per_minute:
            return RateLimitResult(
                allowed=False,
                remaining_minute=0,
                remaining_day=self._per_day - day_count,
                retry_after=60 - datetime.now(timezone.utc).second,
            )

        # Check day limit
        if day_count >= self._per_day:
            return RateLimitResult(
                allowed=False,
                remaining_minute=self._per_minute - minute_count,
                remaining_day=0,
                retry_after=self._seconds_until_midnight(),
            )

        # Increment counters
        pipe = self._redis.pipeline()
        pipe.incr(minute_key)
        pipe.expire(minute_key, 60)
        pipe.incr(day_key)
        pipe.expire(day_key, 86400)
        await pipe.execute()

        return RateLimitResult(
            allowed=True,
            remaining_minute=self._per_minute - minute_count - 1,
            remaining_day=self._per_day - day_count - 1,
        )

    async def check_batch(
        self,
        client_id: UUID,
        count: int,
    ) -> RateLimitResult:
        """Check if batch is allowed and spend the batch's budget.

        The batch route skips the per-document check (skip_per_minute_check=True),
        so this is the only place a batch's requests touch the counters. Both the
        per-minute burst limit and the daily quota must be checked and consumed
        here, or a client could send its whole day as one batch and never be
        paced (issue #24).

        The check and the spend are one transaction. They used to be a bare
        GET then INCR, so two batches arriving together both read the same
        counts, both passed the check against the same budget and both
        incremented — the counters overshot the limit by up to every
        concurrent batch's size. WATCHing the two keys and spending inside
        MULTI/EXEC makes the decision atomic: a concurrent spend on either
        counter aborts the EXEC — redis surfaces that as WatchError — and
        the caller retries against the fresh counts.

        A batch larger than the whole per-minute budget can never fit in
        any window, so it is refused deterministically without entering
        the transaction loop: no amount of retrying helps, and the client
        must split the batch.

        The pipeline runs inside an async-with block, so the watched
        connection is released on every exit path — the denials, a
        WatchError and success alike — instead of leaking one pipeline
        (and its connection) per denied or conflicted batch.

        Args:
            client_id: Client UUID
            count: Number of documents in batch

        Returns:
            RateLimitResult
        """
        minute_key = f"ratelimit:{client_id}:minute:{self._current_minute()}"
        day_key = f"ratelimit:{client_id}:day:{self._current_day()}"

        # An oversize batch can never fit: refuse it up front, deterministically.
        # retry_after stays None on purpose — no window would ever admit this
        # batch, so a retry hint would only invite an infinite retry loop.
        if count > self._per_minute:
            day_count = int(await self._redis.get(day_key) or 0)
            return RateLimitResult(
                allowed=False,
                remaining_minute=0,
                remaining_day=max(0, self._per_day - day_count),
                oversize=True,
            )

        # Bounded so a pathological contention pattern cannot spin forever;
        # a conflict is a concurrent spend landing between our WATCH and
        # EXEC, which is rare and cheaper to retry than to serialize.
        for _attempt in range(20):
            try:
                async with self._redis.pipeline() as pipe:
                    await pipe.watch(minute_key, day_key)
                    minute_count = int(await pipe.get(minute_key) or 0)
                    day_count = int(await pipe.get(day_key) or 0)

                    # Check minute limit
                    if minute_count + count > self._per_minute:
                        return RateLimitResult(
                            allowed=False,
                            remaining_minute=self._per_minute - minute_count,
                            remaining_day=self._per_day - day_count,
                            retry_after=60 - datetime.now(timezone.utc).second,
                        )

                    # Check day limit
                    if day_count + count > self._per_day:
                        return RateLimitResult(
                            allowed=False,
                            remaining_minute=self._per_minute - minute_count,
                            remaining_day=self._per_day - day_count,
                            retry_after=self._seconds_until_midnight(),
                        )

                    # Consume the batch's budget inside the same transaction the
                    # counts were read in: the per-document check never runs for
                    # these documents, so no other code path increments for them.
                    pipe.multi()
                    pipe.incr(minute_key, count)
                    pipe.expire(minute_key, 60)
                    pipe.incr(day_key, count)
                    pipe.expire(day_key, 86400)
                    await pipe.execute()
                    return RateLimitResult(
                        allowed=True,
                        remaining_minute=self._per_minute - minute_count - count,
                        remaining_day=self._per_day - day_count - count,
                    )
            except WatchError:
                # EXEC aborted: another client spent from one of the two
                # counters between our WATCH and EXEC. redis-py raises
                # WatchError instead of returning None from execute(). The
                # async-with block has already reset the pipeline; retry
                # against the fresh counts.
                continue

        # Contention never resolved within the bound. Refuse the batch with
        # the same denied shape every other rejection uses, so the caller
        # answers with a proper 429 (retry shortly) instead of an unhandled
        # error — refusing is always safe, overshooting the limit is not.
        return RateLimitResult(
            allowed=False,
            remaining_minute=0,
            remaining_day=0,
            retry_after=1,
        )

    async def check_user_day(
        self,
        instance_id: UUID,
        user_id: UUID,
        cap: int,
    ) -> RateLimitResult:
        """Count one request against a user's daily cap and say if it is within it.

        The unit is a request that reaches the ingestion entry, not an extracted
        memory: the number of memories is not known until extraction, long after
        the caller must be answered. The day is the UTC day. The key outlives it
        by a day so a clock skew between hosts cannot reopen yesterday's count.
        """
        key = f"ratelimit:user_day:{instance_id}:{user_id}:{self._current_day()}"
        pipe = self._redis.pipeline()
        pipe.incr(key)
        pipe.expire(key, 2 * 86400)
        count = int((await pipe.execute())[0])
        if count > cap:
            return RateLimitResult(
                allowed=False,
                remaining_minute=self._per_minute,
                remaining_day=0,
                retry_after=self._seconds_until_midnight(),
            )
        return RateLimitResult(
            allowed=True,
            remaining_minute=self._per_minute,
            remaining_day=cap - count,
        )

    def _current_minute(self) -> str:
        """Get current minute as YYYYMMDDHHMM string."""
        return datetime.now(timezone.utc).strftime("%Y%m%d%H%M")

    def _current_day(self) -> str:
        """Get current day as YYYYMMDD string."""
        return datetime.now(timezone.utc).strftime("%Y%m%d")

    def _seconds_until_midnight(self) -> int:
        """Calculate seconds until next UTC midnight."""
        now = datetime.now(timezone.utc)
        midnight = (now + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return int((midnight - now).total_seconds())
