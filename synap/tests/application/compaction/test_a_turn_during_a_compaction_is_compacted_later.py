"""Issue #18: a turn stored while a compaction runs is compacted later.

The idle check and the backlog query compare message counts, because the
compaction's `created_at` is set after the model call and is newer than that turn.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from sqlalchemy import text

from synap.cloud.application.compaction.worker import CompactionWorker

NOW = datetime.now(timezone.utc)
# The compaction was stored an hour ago; one turn was stored 30 s before it,
# during the model call.
COMPACTED_AT = NOW - timedelta(hours=1)
MID_COMPACTION = COMPACTED_AT - timedelta(seconds=30)


def _compaction(covered):
    smr = {} if covered is None else {"message_count": covered}
    return SimpleNamespace(metadata=SimpleNamespace(created_at=COMPACTED_AT, source_message_range=smr))


def _conv(message_count, last_message_at=MID_COMPACTION):
    return {"conversation_id": "c1", "instance_id": "inst-1",
            "last_message_at": last_message_at, "message_count": message_count}


async def _should_compact(compaction, conv):
    w = CompactionWorker()
    w.storage = MagicMock(get_latest=AsyncMock(return_value=compaction))
    w._flush_promotion = AsyncMock()
    w._get_instance_thresholds = AsyncMock(return_value=(1, 1, 1, 5))
    with patch("synap.cloud.application.compaction.instance_config.automatic_compaction_enabled",
               AsyncMock(return_value=True)):
        return (await w._should_compact_conversation(conv))[0]


class TestTheIdleCheck:

    @pytest.mark.asyncio
    async def test_compacts_a_turn_that_arrived_during_the_compaction(self):
        assert await _should_compact(_compaction(covered=4), _conv(message_count=5))

    @pytest.mark.asyncio
    async def test_skips_a_conversation_the_compaction_covers(self):
        assert not await _should_compact(_compaction(covered=5), _conv(message_count=5))

    @pytest.mark.asyncio
    async def test_a_compaction_with_no_count_keeps_the_timestamp_check(self):
        old = _compaction(covered=None)
        assert not await _should_compact(old, _conv(message_count=5))
        assert await _should_compact(old, _conv(message_count=5, last_message_at=COMPACTED_AT + timedelta(seconds=5)))


# --- the backlog query, against a real Postgres --------------------------------

TEST_DSN = os.environ.get("SYNAP_TEST_DATABASE_URL")
requires_pg = pytest.mark.skipif(not TEST_DSN, reason="SYNAP_TEST_DATABASE_URL is not set")
_BASELINE = Path(__file__).resolve().parents[3] / "db" / "baseline.sql"


def _ddl(kind: str, name: str) -> str:
    sql = _BASELINE.read_text()
    start = sql.index(f"CREATE {kind} public.{name} ")
    return sql[start:sql.index(");", start) + 2].replace("public.", "")


def _raw(dsn: str) -> str:
    return dsn.replace("postgresql+asyncpg://", "postgresql://").replace("+asyncpg", "")


@pytest_asyncio.fixture
async def backlog(monkeypatch):
    """`get_unflushed_idle_conversations` on a throwaway schema with the real tables."""
    import asyncpg
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from synap.cloud.application.compaction import storage as storage_mod

    schema = f"idle_{uuid.uuid4().hex[:12]}"
    settings = {"search_path": schema}
    conn = await asyncpg.connect(_raw(TEST_DSN), server_settings=settings)
    try:
        await conn.execute(f'CREATE SCHEMA "{schema}"')
        for kind, name in (("TYPE", "conversation_status"), ("TYPE", "instance_status"),
                           ("TABLE", "instance"), ("TABLE", "conversation"),
                           ("TABLE", "compacted_contexts")):
            await conn.execute(_ddl(kind, name))
        await conn.execute("INSERT INTO instance (instance_id, client_id, instance_name, instance_metadata, agent_type)"
                           " VALUES ('inst-1', 'cl', 'i', '{}', 'chat')")
    finally:
        await conn.close()
    engine = create_async_engine(_raw(TEST_DSN).replace("postgresql://", "postgresql+asyncpg://", 1),
                                 connect_args={"server_settings": settings})
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(storage_mod, "get_session_factory", lambda: factory)

    async def add(conversation_id, message_count, covered=None):
        smr = {} if covered is None else {"message_count": covered}
        async with factory() as s:
            await s.execute(text(
                "INSERT INTO conversation (conversation_id, instance_id, user_id, customer_id, status,"
                " last_message_at, message_count, promoted_message_count)"
                " VALUES (:c, 'inst-1', 'u', 'cu', 'active', :at, :n, :n)"),
                {"c": conversation_id, "at": MID_COMPACTION, "n": message_count})
            await s.execute(text(
                "INSERT INTO compacted_contexts (instance_id, client_id, conversation_id, version,"
                " compacted_content, original_token_count, compacted_token_count, compression_ratio,"
                " validation_score, trigger_type, created_at)"
                " VALUES ('inst-1', 'cl', :c, 1, CAST(:body AS jsonb), 10, 5, 0.5, 1, 'idle_period', :created)"),
                {"c": conversation_id, "created": COMPACTED_AT,
                 "body": json.dumps({"metadata": {"source_message_range": smr}})})
            await s.commit()

    try:
        yield add, storage_mod.CompactionStorage()
    finally:
        await engine.dispose()
        conn = await asyncpg.connect(_raw(TEST_DSN))
        try:
            await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
        finally:
            await conn.close()


@requires_pg
class TestTheBacklogQuery:
    """Every row is fully promoted, so only the compaction half of the query decides."""

    @pytest.mark.asyncio
    async def test_returns_a_conversation_with_a_turn_after_its_compaction(self, backlog):
        add, storage = backlog
        await add("mid-turn", message_count=5, covered=4)
        await add("covered", message_count=5, covered=5)
        await add("old-record", message_count=5)

        rows = await storage.get_unflushed_idle_conversations(NOW, None, 10)

        assert [r["conversation_id"] for r in rows] == ["mid-turn"]
