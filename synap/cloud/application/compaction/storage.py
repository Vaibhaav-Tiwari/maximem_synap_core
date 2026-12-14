"""
Compaction Storage: Redis + Postgres backend for compacted context.

Implements dual-storage strategy per D6:
- Redis: Hot cache for fast access (1 hour TTL)
- Postgres: Persistent storage with versioning
"""
import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager, suppress
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import redis.asyncio as redis
from redis.exceptions import WatchError
from sqlalchemy import select, func, text
from sqlalchemy.ext.asyncio import AsyncSession

from synap.cloud.database.connection import get_session_factory
from synap.cloud.shared.conversation_id_norm import coerce_conversation_id

from .models import (
    CompactedContext,
    ConversationMessage
)


logger = logging.getLogger(__name__)

_CLEAR_OLDER_FAILURE = """
local value = redis.call('GET', KEYS[1])
if not value then return 0 end
local ok, marker = pcall(cjson.decode, value)
if not ok or type(marker) ~= 'table' then return 0 end
-- Older markers without an integer timestamp expire by TTL; never delete one blindly.
local failed_at = tonumber(marker.failed_at_epoch_us)
if failed_at and failed_at <= tonumber(ARGV[1]) then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


def _epoch_microseconds(value: datetime) -> int:
    """Use integer UTC time for ordering failure and success attempts."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    delta = value.astimezone(timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


async def _compare_and_write(r, key: str, token: str, action: str, ttl_seconds: int = 0) -> bool:
    """Atomically apply ``action`` to ``key`` only while ``token`` owns it.

    Uses WATCH/MULTI (rather than a Lua script) so the check-and-write stays
    atomic on any Redis backend, including the in-memory test double.
    """
    async with r.pipeline(transaction=True) as pipe:
        while True:
            try:
                await pipe.watch(key)
                if await pipe.get(key) != token:
                    await pipe.unwatch()
                    return False
                pipe.multi()
                if action == "delete":
                    pipe.delete(key)
                else:
                    pipe.pexpire(key, int(ttl_seconds * 1000))
                await pipe.execute()
                return True
            except WatchError:
                continue  # key changed between watch and write: re-check


class CompactionStorage:
    """
    Dual storage for compacted context.

    - Redis: Hot cache for fast access (1 hour TTL)
    - Postgres: Persistent storage with versioning
    """

    # Backoff between retries when a lock refresh hits a transient Redis
    # error. Short on purpose: the retries must fit inside the lock TTL.
    LOCK_RETRY_BACKOFF_SECONDS = 0.5

    def __init__(
        self,
        redis_url: Optional[str] = None
    ):
        """
        Initialize storage.

        Args:
            redis_url: Redis connection URL. Defaults to localhost.
        """
        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379")
        self._redis: Optional[redis.Redis] = None

    async def _get_redis(self) -> redis.Redis:
        """Get or create Redis connection."""
        if self._redis is None:
            self._redis = redis.from_url(self.redis_url, decode_responses=True)
        return self._redis

    # ==========================================================================
    # Redis Operations (Hot Cache)
    # ==========================================================================

    async def get_from_cache(
        self,
        conversation_id: str,
    ) -> Optional[CompactedContext]:
        """Get compacted context from Redis cache."""
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            key = self._cache_key(conversation_id)

            data = await r.get(key)
            if data:
                return CompactedContext.from_dict(json.loads(data))
        except Exception as e:
            logger.warning(f"Redis cache read failed: {e}")
        
        return None

    async def set_in_cache(
        self,
        context: CompactedContext,
        ttl_seconds: int = 3600  # 1 hour
    ):
        """Set compacted context in Redis cache."""
        try:
            r = await self._get_redis()
            key = self._cache_key(coerce_conversation_id(context.metadata.conversation_id))

            await r.setex(
                key,
                ttl_seconds,
                json.dumps(context.to_dict())
            )
        except Exception as e:
            logger.warning(f"Redis cache write failed (non-fatal): {e}")

    async def invalidate_cache(self, conversation_id: str):
        """Invalidate cached compacted context."""
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            key = self._cache_key(conversation_id)
            await r.delete(key)
        except Exception as e:
            logger.warning(f"Redis cache invalidation failed: {e}")

    def _cache_key(self, conversation_id: str) -> str:
        """Generate Redis cache key."""
        return f"compacted:{conversation_id}:latest"

    # ==========================================================================
    # Compaction Lock (prevent concurrent compaction)
    # ==========================================================================

    async def is_compaction_in_progress(self, conversation_id: str) -> bool:
        """Check if compaction is already in progress."""
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            key = f"compacting:{conversation_id}"
            result = await r.exists(key)
            return result > 0
        except Exception as e:
            logger.warning(f"Redis lock check failed: {e}")
            return False

    async def set_compaction_in_progress(
        self,
        conversation_id: str,
        ttl_seconds: int = 120  # 2 minute timeout
    ) -> Optional[str]:
        """Atomically set compaction lock.

        Returns the owning token when the lock is acquired, None when it is
        already held. The token must be passed to ``clear_compaction_in_progress``
        so an expired run cannot release another run's lock.
        """
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            key = f"compacting:{conversation_id}"
            token = uuid4().hex
            result = await r.set(key, token, ex=ttl_seconds, nx=True)
            return token if result else None  # SET NX returns None if key already exists
        except Exception as e:
            logger.warning(f"Redis lock set failed: {e}")
            return None

    async def refresh_compaction_lock(
        self,
        conversation_id: str,
        token: str,
        ttl_seconds: int = 120
    ) -> bool:
        """Extend the lock TTL only when ``token`` still owns it."""
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            return await self._refresh_compaction_lock_strict(
                conversation_id, token, ttl_seconds
            )
        except Exception as e:
            logger.warning(f"Redis lock refresh failed: {e}")
            return False

    async def _refresh_compaction_lock_strict(
        self,
        conversation_id: str,
        token: str,
        ttl_seconds: int = 120
    ) -> bool:
        """Like ``refresh_compaction_lock`` but lets Redis errors raise.

        The renewal loop needs the distinction the swallowing version hides:
        ``False`` means the token is verifiably gone, while a raised error
        means ownership is merely unknown (a transient Redis outage) and the
        refresh can be retried before the TTL expires.
        """
        r = await self._get_redis()
        key = f"compacting:{coerce_conversation_id(conversation_id)}"
        return await _compare_and_write(r, key, token, "pexpire", ttl_seconds)

    async def clear_compaction_in_progress(self, conversation_id: str, token: Optional[str] = None):
        """Clear compaction in progress flag.

        With a token, only deletes the lock when that token still owns it
        (compare-and-delete), so a run whose lock expired mid-run cannot
        release another run's lock. Without a token the delete is
        unconditional (admin/cleanup paths).
        """
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            key = f"compacting:{conversation_id}"
            if token is None:
                await r.delete(key)
            else:
                await _compare_and_write(r, key, token, "delete")
        except Exception as e:
            logger.warning(f"Redis lock clear failed: {e}")

    async def set_compaction_failed(self, conversation_id: str, error: str) -> None:
        """Record the most recent failure for one hour (best effort)."""
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            failed_at = datetime.now(timezone.utc)
            await r.setex(
                f"compaction_failed:{conversation_id}",
                3600,
                json.dumps({
                    "error_message": str(error),
                    "failed_at": failed_at.isoformat(),
                    "failed_at_epoch_us": _epoch_microseconds(failed_at),
                }),
            )
        except Exception as e:
            logger.warning(f"Redis failure marker write failed: {e}")

    async def get_compaction_failure(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Return the most recent failure marker, if present."""
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            data = await r.get(f"compaction_failed:{conversation_id}")
            return json.loads(data) if data else None
        except Exception as e:
            logger.warning(f"Redis failure marker read failed: {e}")
            return None

    async def clear_compaction_failed(self, conversation_id: str, succeeded_at: datetime) -> None:
        """Atomically clear only a failure older than this successful result."""
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            await r.eval(
                _CLEAR_OLDER_FAILURE,
                1,
                f"compaction_failed:{conversation_id}",
                _epoch_microseconds(succeeded_at),
            )
        except Exception as e:
            logger.warning(f"Redis failure marker clear failed: {e}")

    @asynccontextmanager
    async def compaction_lock(self, conversation_id: str, ttl_seconds: int = 120):
        """Acquire the compaction lock, renew it while held, release on exit.

        Yields the owning token, or None when the lock is held elsewhere.
        Renewal keeps a slow compaction from losing the lock mid-run; the
        token-scoped release keeps an expired run from deleting the next
        run's lock.
        """
        token = await self.set_compaction_in_progress(conversation_id, ttl_seconds)
        if not token:
            yield None
            return
        renewal = asyncio.create_task(
            self._renew_lock_loop(
                conversation_id,
                token,
                ttl_seconds,
                protected_task=asyncio.current_task(),
            )
        )
        try:
            yield token
        finally:
            renewal.cancel()
            with suppress(asyncio.CancelledError):
                await renewal
            await self.clear_compaction_in_progress(conversation_id, token)

    @asynccontextmanager
    async def held_compaction_lock(self, conversation_id: str, token: Optional[str], ttl_seconds: int = 120):
        """Renew an already-held lock and release it with its token on exit.

        For the fire-and-forget paths where the lock is acquired in the
        request handler and released in the spawned compaction task. A None
        token (legacy caller that did not thread its token) skips renewal
        and falls back to the unconditional release.
        """
        if not token:
            try:
                yield
            finally:
                await self.clear_compaction_in_progress(conversation_id)
            return
        renewal = asyncio.create_task(
            self._renew_lock_loop(
                conversation_id,
                token,
                ttl_seconds,
                protected_task=asyncio.current_task(),
            )
        )
        try:
            yield
        finally:
            renewal.cancel()
            with suppress(asyncio.CancelledError):
                await renewal
            await self.clear_compaction_in_progress(conversation_id, token)

    async def _renew_lock_loop(
        self,
        conversation_id: str,
        token: str,
        ttl_seconds: int,
        protected_task: Optional["asyncio.Task"] = None,
    ):
        """Refresh the lock TTL periodically until cancelled or lost.

        A failed refresh used to mean "lost" — but a transient Redis error
        (a brief outage, a dropped connection) fails the refresh exactly
        like a token that was taken over, so one blip silently stopped
        renewal while compaction kept running unprotected. Transient errors
        are now retried on a short backoff until the TTL budget is spent;
        when ownership still cannot be confirmed by then — or the token is
        verifiably gone — renewal stops and the protected work is cancelled,
        so nothing is written without holding the lock.
        """
        conversation_id = coerce_conversation_id(conversation_id)
        interval = max(ttl_seconds / 3, 1)
        # The monotonic time of the last confirmed refresh — the moment the
        # TTL clock actually restarted. The retry budget below is measured
        # from here, not from the first failure.
        last_confirmed = time.monotonic()
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await self._refresh_compaction_lock_strict(
                    conversation_id, token, ttl_seconds
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(
                    f"Compaction lock refresh for {conversation_id} hit a "
                    f"transient Redis error ({e}); retrying before the TTL expires"
                )
                if await self._retry_refresh_within_ttl(
                    conversation_id,
                    token,
                    ttl_seconds,
                    deadline=last_confirmed + ttl_seconds,
                ):
                    last_confirmed = time.monotonic()
                    continue
                renewed = False
            if not renewed:
                logger.warning(
                    f"Compaction lock for {conversation_id} can no longer be "
                    "confirmed as ours (expired and taken over, released, or "
                    "unconfirmed after transient errors); aborting protected work"
                )
                await self._abort_protected_work(conversation_id, protected_task)
                return
            last_confirmed = time.monotonic()

    async def _retry_refresh_within_ttl(
        self, conversation_id: str, token: str, ttl_seconds: int, deadline: float
    ) -> bool:
        """Retry a failed refresh on a short backoff until the lock could expire.

        ``deadline`` is the monotonic time the lock actually expires — the
        last confirmed refresh plus the TTL — not "now plus the TTL": the
        retries must never outlive the lock they are trying to save. Each
        Redis attempt is bounded by the same deadline, so a hung call cannot
        consume the remaining budget silently.

        Returns True when ownership was re-confirmed (the lock refreshed),
        False when the TTL would expire without a confirmation — the lock
        cannot outlive the TTL without a renewal anyway, so past that point
        ownership is unknowable and the holder must abort.
        """
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(self.LOCK_RETRY_BACKOFF_SECONDS, remaining))
            try:
                # A strict refresh that returns False is definitive: Redis
                # answered and the token is not ours. Only another error is
                # worth retrying.
                return await asyncio.wait_for(
                    self._refresh_compaction_lock_strict(
                        conversation_id, token, ttl_seconds
                    ),
                    timeout=deadline - time.monotonic(),
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                if time.monotonic() >= deadline:
                    return False

    async def _abort_protected_work(
        self, conversation_id: str, protected_task: Optional["asyncio.Task"]
    ) -> None:
        """Cancel the compaction that ran under a lock we can no longer confirm."""
        if protected_task is None or protected_task.done():
            return
        logger.error(
            f"Cancelling compaction for {conversation_id}: its lock is no "
            "longer confirmed as ours, so continuing could run concurrently "
            "with another compaction"
        )
        await self._mark_lock_lost_failure(conversation_id)
        protected_task.cancel()

    async def _mark_lock_lost_failure(self, conversation_id: str) -> None:
        """Best-effort failure marker for a run aborted on a lost lock.

        Without it a cancelled run is invisible to status reporting: the
        conversation reads as "in progress" until the lock TTL passes and
        then as if nothing happened. The same ``compaction_failed`` key the
        API paths write is used, so ``get_compaction_status()`` reports the
        abort as a failed compaction.
        """
        await self.set_compaction_failed(
            conversation_id,
            "Compaction aborted: its lock could no longer be confirmed as ours",
        )

    # ==========================================================================
    # Postgres Operations (Persistent Storage)
    # ==========================================================================

    async def save(self, context: CompactedContext):
        """Save compacted context to both Redis and Postgres in parallel.

        Redis failure is non-fatal (already logged inside set_in_cache).
        Postgres failure propagates since it's the persistent store.
        """
        import asyncio
        redis_result, postgres_result = await asyncio.gather(
            self.set_in_cache(context),
            self._save_to_postgres(context),
            return_exceptions=True,
        )
        # Postgres failure must propagate
        if isinstance(postgres_result, Exception):
            raise postgres_result

    async def _save_to_postgres(self, context: CompactedContext):
        """Save to Postgres with versioning."""
        session_factory = get_session_factory()
        # FK ``compacted_contexts.conversation_id`` references ``conversation``
        # whose rows are keyed by the coerced UUID5. Writes must use the same
        # shape — otherwise ``manual_api`` compactions (which arrive with the
        # raw ``pgv2_xxx`` form) violate the FK.
        conv_id = coerce_conversation_id(context.metadata.conversation_id)

        async with session_factory() as session:
            try:
                # Get next version number
                version = await self._get_next_version(
                    session,
                    conv_id,
                )

                # Store the record version in metadata so it's included in serialized JSON
                context.metadata.version = version

                # Ensure created_at is timezone-aware
                created_at = context.metadata.created_at
                if created_at and created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=timezone.utc)

                # Insert record (CAST for UUID/JSONB columns - asyncpg is strict)
                client_id_val = context.metadata.client_id if hasattr(context.metadata, 'client_id') else context.metadata.instance_id
                await session.execute(
                    text("""
                    INSERT INTO compacted_contexts (
                        id, instance_id, client_id, conversation_id, version,
                        compacted_content, original_token_count,
                        compacted_token_count, compression_ratio,
                        validation_score, trigger_type, created_at
                    ) VALUES (
                        CAST(:id AS uuid), :instance_id, :client_id, :conversation_id, :version,
                        CAST(:compacted_content AS jsonb), :original_token_count,
                        :compacted_token_count, :compression_ratio,
                        :validation_score, :trigger_type, :created_at
                    )
                    """),
                    {
                        "id": str(uuid4()),
                        "instance_id": context.metadata.instance_id,
                        "client_id": client_id_val,
                        "conversation_id": conv_id,
                        "version": version,
                        "compacted_content": json.dumps(context.to_dict()),
                        "original_token_count": context.metadata.original_token_count,
                        "compacted_token_count": context.metadata.compacted_token_count,
                        "compression_ratio": context.metadata.compression_ratio,
                        "validation_score": context.quality_assurance.validation_score,
                        "trigger_type": context.metadata.trigger_type.value,
                        "created_at": created_at
                    }
                )
                
                await session.commit()

                # Cleanup old versions (best-effort, failure doesn't fail the save)
                try:
                    await self._cleanup_old_versions(
                        session,
                        conv_id,
                    )
                except Exception as cleanup_err:
                    logger.warning(f"Version cleanup failed (non-fatal): {cleanup_err}")

            except Exception as e:
                await session.rollback()
                logger.error(f"Failed to save compacted context to Postgres: {e}")
                raise

    async def _cleanup_old_versions(
        self,
        session: AsyncSession,
        conversation_id: str,
        keep: int = 3
    ):
        """Delete compaction versions older than the latest `keep`.

        Runs after a successful save to prevent unbounded DB growth.
        """
        await session.execute(
            text("""
            DELETE FROM compacted_contexts
            WHERE conversation_id = :conversation_id
              AND version <= (
                  SELECT COALESCE(MAX(version), 0) - :keep
                  FROM compacted_contexts
                  WHERE conversation_id = :conversation_id
              )
            """),
            {"conversation_id": conversation_id, "keep": keep}
        )
        await session.commit()

    async def _get_next_version(
        self,
        session: AsyncSession,
        conversation_id: str,
    ) -> int:
        """Get next version number for a conversation's compaction."""
        result = await session.execute(
            text("""
            SELECT COALESCE(MAX(version), 0) + 1
            FROM compacted_contexts
            WHERE conversation_id = :conversation_id
            """),
            {"conversation_id": conversation_id}
        )

        version = result.scalar()
        return version or 1

    async def get_latest(
        self,
        conversation_id: str,
    ) -> Optional[CompactedContext]:
        """Get latest compacted context (cache first, then Postgres)."""
        conversation_id = coerce_conversation_id(conversation_id)
        # Try cache first
        cached = await self.get_from_cache(conversation_id)
        if cached:
            return cached

        # Fall back to Postgres
        return await self._get_from_postgres(conversation_id)

    async def _get_from_postgres(
        self,
        conversation_id: str,
    ) -> Optional[CompactedContext]:
        """Get latest from Postgres."""
        session_factory = get_session_factory()

        async with session_factory() as session:
            result = await session.execute(
                text("""
                SELECT compacted_content, version
                FROM compacted_contexts
                WHERE conversation_id = :conversation_id
                ORDER BY version DESC
                LIMIT 1
                """),
                {"conversation_id": conversation_id}
            )

            row = result.first()
            if row:
                data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
                context = CompactedContext.from_dict(data)
                context.metadata.version = row[1]
                return context

        return None

    async def get_version(
        self,
        conversation_id: str,
        version: int,
    ) -> Optional[CompactedContext]:
        """Get specific version of compacted context."""
        conversation_id = coerce_conversation_id(conversation_id)
        session_factory = get_session_factory()

        async with session_factory() as session:
            result = await session.execute(
                text("""
                SELECT compacted_content, version
                FROM compacted_contexts
                WHERE conversation_id = :conversation_id
                  AND version = :version
                """),
                {
                    "conversation_id": conversation_id,
                    "version": version,
                }
            )

            row = result.first()
            if row:
                data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
                context = CompactedContext.from_dict(data)
                context.metadata.version = row[1]
                return context

        return None

    # ==========================================================================
    # Worker Support Methods
    # ==========================================================================

    async def get_active_conversations(
        self,
        since: datetime
    ) -> List[Dict[str, Any]]:
        """Get conversations with recent activity."""
        session_factory = get_session_factory()
        
        async with session_factory() as session:
            try:
                result = await session.execute(
                    text("""
                    SELECT
                        c.conversation_id::text,
                        c.instance_id,
                        c.last_message_at,
                        c.message_count,
                        c.approximate_token_count as current_token_count,
                        c.user_id,
                        c.customer_id,
                        i.client_id,
                        -- The rung this conversation was opened at. Compaction
                        -- summarises a conversation and hands the result on,
                        -- so it has to know where the conversation sits, and
                        -- customer_id/user_id cannot say "the high-street
                        -- practice". NULL for every conversation that named no
                        -- rung, which is all of them today.
                        c.scope_path
                    FROM conversation c
                    JOIN instance i ON c.instance_id = i.instance_id
                    WHERE c.last_message_at >= :since
                      AND c.status = 'active'
                    ORDER BY c.last_message_at DESC
                    LIMIT 100
                    """),
                    {"since": since}
                )

                rows = result.fetchall()
                return [
                    {
                        "conversation_id": row[0],
                        "instance_id": row[1],
                        "last_message_at": row[2],
                        "message_count": row[3],
                        "current_token_count": row[4],
                        "user_id": row[5],
                        "customer_id": row[6],
                        "client_id": row[7],
                        "scope_path": row[8],
                    }
                    for row in rows
                ]
            except Exception as e:
                logger.warning(f"Failed to get active conversations: {e}")
                return []

    async def get_unflushed_idle_conversations(
        self,
        before: datetime,
        after: Optional[tuple] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """One page of active conversations last touched before ``before`` that still hold
        content nothing has flushed: turns not yet promoted to long-term memory, or turns
        newer than the latest compaction. Newest first; ``after`` is the
        ``(last_message_at, conversation_id)`` of the last row of the previous page."""
        session_factory = get_session_factory()
        params: Dict[str, Any] = {"before": before, "lim": limit}
        cursor = ""
        if after is not None:
            cursor = "AND (c.last_message_at, c.conversation_id::text) < (:after_at, :after_id)"
            params["after_at"], params["after_id"] = after

        async with session_factory() as session:
            try:
                result = await session.execute(
                    text(f"""
                    SELECT
                        c.conversation_id::text,
                        c.instance_id,
                        c.last_message_at,
                        c.message_count,
                        c.approximate_token_count as current_token_count,
                        c.user_id,
                        c.customer_id,
                        i.client_id,
                        c.scope_path
                    FROM conversation c
                    JOIN instance i ON c.instance_id = i.instance_id
                    WHERE c.last_message_at < :before
                      AND c.status = 'active'
                      AND (
                          c.promoted_message_count < c.message_count
                          OR NOT EXISTS (
                              -- Covered when the compaction counted every message.
                              -- Not by created_at: it is set after the model call,
                              -- so a turn stored during the call is older than it.
                              -- A record without the count keeps the old check.
                              SELECT 1 FROM compacted_contexts cc
                              WHERE cc.conversation_id = c.conversation_id
                                AND COALESCE(
                                    CASE WHEN cc.compacted_content #>> '{{metadata,source_message_range,message_count}}' ~ '^[0-9]+$'
                                         THEN (cc.compacted_content #>> '{{metadata,source_message_range,message_count}}')::int >= c.message_count
                                    END,
                                    cc.created_at >= c.last_message_at
                                )
                          )
                      )
                      {cursor}
                    ORDER BY c.last_message_at DESC, c.conversation_id::text DESC
                    LIMIT :lim
                    """),
                    params,
                )
                return [
                    {
                        "conversation_id": row[0],
                        "instance_id": row[1],
                        "last_message_at": row[2],
                        "message_count": row[3],
                        "current_token_count": row[4],
                        "user_id": row[5],
                        "customer_id": row[6],
                        "client_id": row[7],
                        "scope_path": row[8],
                    }
                    for row in result.fetchall()
                ]
            except Exception as e:
                logger.warning(f"Failed to get idle conversations: {e}")
                return []

    async def load_conversation_messages(
        self,
        conversation_id: str
    ) -> List[ConversationMessage]:
        """Load messages for a conversation."""
        conversation_id = coerce_conversation_id(conversation_id)
        session_factory = get_session_factory()
        
        async with session_factory() as session:
            try:
                result = await session.execute(
                    text("""
                    SELECT
                        message_id::text,
                        message_type::text as role,
                        content::text,
                        timestamp,
                        metadata::text
                    FROM message
                    WHERE conversation_id = :conversation_id
                      AND message_type IN ('user', 'assistant')
                    ORDER BY timestamp ASC, message_id ASC
                    """),
                    {"conversation_id": conversation_id}
                )

                rows = result.fetchall()
                messages = []
                for row in rows:
                    # Content is stored as JSONB. After ::text cast and
                    # json.loads it may be a str (if stored via json.dumps(str))
                    # or a dict (legacy/external inserts). Normalise to str.
                    raw_content = json.loads(row[2]) if row[2] else ""
                    if isinstance(raw_content, str):
                        content = raw_content
                    elif isinstance(raw_content, dict):
                        content = raw_content.get("text", str(raw_content))
                    else:
                        content = str(raw_content)

                    messages.append(
                        ConversationMessage(
                            message_id=row[0],
                            role=row[1],
                            content=content,
                            timestamp=row[3],
                            metadata=json.loads(row[4]) if row[4] else None,
                        )
                    )
                return messages
            except Exception as e:
                logger.warning(f"Failed to load conversation messages: {e}")
                return []

    async def load_messages_since_compaction(
        self,
        conversation_id: str,
        cutoff_timestamp: str,
    ) -> List[ConversationMessage]:
        """Load messages that arrived after the last compaction cutoff.

        Args:
            conversation_id: The conversation to load messages for.
            cutoff_timestamp: ISO timestamp from source_message_range.end_timestamp.
                Only messages with timestamp strictly after this are returned.
        """
        conversation_id = coerce_conversation_id(conversation_id)
        session_factory = get_session_factory()

        async with session_factory() as session:
            try:
                result = await session.execute(
                    text("""
                    SELECT
                        message_id::text,
                        message_type::text as role,
                        content::text,
                        timestamp,
                        metadata::text
                    FROM message
                    WHERE conversation_id = :conversation_id
                      AND message_type IN ('user', 'assistant')
                      AND timestamp > CAST(:cutoff_timestamp AS timestamptz)
                    ORDER BY timestamp ASC, message_id ASC
                    """),
                    {
                        "conversation_id": conversation_id,
                        "cutoff_timestamp": cutoff_timestamp,
                    }
                )

                rows = result.fetchall()
                messages = []
                for row in rows:
                    raw_content = json.loads(row[2]) if row[2] else ""
                    if isinstance(raw_content, str):
                        content = raw_content
                    elif isinstance(raw_content, dict):
                        content = raw_content.get("text", str(raw_content))
                    else:
                        content = str(raw_content)

                    messages.append(
                        ConversationMessage(
                            message_id=row[0],
                            role=row[1],
                            content=content,
                            timestamp=row[3],
                            metadata=json.loads(row[4]) if row[4] else None,
                        )
                    )
                return messages
            except Exception as e:
                logger.warning(f"Failed to load messages since compaction: {e}")
                return []

    # ==========================================================================
    # Redis Raw Message Buffer
    # ==========================================================================

    async def load_raw_messages_from_redis(
        self,
        conversation_id: str,
        after_timestamp: Optional[str] = None,
    ) -> List[ConversationMessage]:
        """Load raw buffered messages from Redis.

        The ConversationTracker RPUSHes each turn to
        ``conv_messages:{conversation_id}``.  This method reads them back,
        optionally filtering to only messages after *after_timestamp*
        (ISO 8601 string from the last compaction's source_message_range).

        Returns an empty list on any failure (non-fatal).
        """
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            redis_key = f"conv_messages:{conversation_id}"
            raw_entries = await r.lrange(redis_key, 0, -1)

            messages = []
            for entry_str in raw_entries:
                entry = json.loads(entry_str)
                msg_ts = entry.get("timestamp", "")

                if after_timestamp and msg_ts <= after_timestamp:
                    continue

                messages.append(ConversationMessage(
                    message_id=entry["message_id"],
                    role=entry["role"],
                    content=entry["content"],
                    timestamp=(
                        datetime.fromisoformat(msg_ts) if msg_ts
                        else datetime.now(timezone.utc)
                    ),
                    metadata=None,
                ))
            return messages
        except Exception as e:
            logger.warning(f"Failed to load raw messages from Redis: {e}")
            return []

    async def trim_raw_messages(
        self,
        conversation_id: str,
        up_to_timestamp: str,
    ) -> int:
        """Remove compacted messages from the Redis raw buffer.

        Trims entries whose timestamp <= *up_to_timestamp*.
        Returns the number of entries removed.
        """
        conversation_id = coerce_conversation_id(conversation_id)
        try:
            r = await self._get_redis()
            redis_key = f"conv_messages:{conversation_id}"
            raw_entries = await r.lrange(redis_key, 0, -1)

            trim_index = -1
            for i, entry_str in enumerate(raw_entries):
                entry = json.loads(entry_str)
                if entry.get("timestamp", "") <= up_to_timestamp:
                    trim_index = i

            if trim_index >= 0:
                await r.ltrim(redis_key, trim_index + 1, -1)
                return trim_index + 1
            return 0
        except Exception as e:
            logger.warning(f"Redis buffer trim failed (non-fatal): {e}")
            return 0

    # ==========================================================================
    # Cleanup
    # ==========================================================================

    async def close(self):
        """Close connections."""
        if self._redis:
            await self._redis.close()
