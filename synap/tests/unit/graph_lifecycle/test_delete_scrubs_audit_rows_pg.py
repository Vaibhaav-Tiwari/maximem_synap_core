"""Which memory_actions rows a delete leaves blank, against a real Postgres (#11).

The delete route, its retention retry and forget all blank a memory's audit rows
with `_scrub_actions`. The route tests check that it runs; this runs its SQL on
the real `memory_actions` table, created from `synap/db/baseline.sql`.

Needs SYNAP_TEST_DATABASE_URL. Everything is created in a schema of its own and
dropped afterwards.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

TEST_DSN = os.environ.get("SYNAP_TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(not TEST_DSN, reason="SYNAP_TEST_DATABASE_URL is not set")

_BASELINE = Path(__file__).resolve().parents[3] / "db" / "baseline.sql"


def _raw(dsn: str) -> str:
    return dsn.replace("postgresql+asyncpg://", "postgresql://").replace("+asyncpg", "")


def _memory_actions_ddl() -> str:
    sql = _BASELINE.read_text()
    start = sql.index("CREATE TABLE public.memory_actions (")
    return sql[start:sql.index(");", start) + 2].replace("public.", "")


@pytest_asyncio.fixture
async def sessions():
    import asyncpg

    schema = f"scrub_{uuid.uuid4().hex[:12]}"
    settings = {"search_path": schema}
    conn = await asyncpg.connect(_raw(TEST_DSN), server_settings=settings)
    try:
        await conn.execute(f'CREATE SCHEMA "{schema}"')
        await conn.execute(_memory_actions_ddl())
    finally:
        await conn.close()

    engine = create_async_engine(
        _raw(TEST_DSN).replace("postgresql://", "postgresql+asyncpg://", 1),
        connect_args={"server_settings": settings},
    )
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()
        conn = await asyncpg.connect(_raw(TEST_DSN))
        try:
            await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
        finally:
            await conn.close()


async def _add(session, client, action, memory, content=None, previous=None, replaced_by=None):
    row_id = str(uuid.uuid4())
    await session.execute(text("""
        INSERT INTO memory_actions (id, correlation_id, client_id, instance_id, customer_id,
                                    action, memory_id, replaced_by_memory_id, content,
                                    previous_content)
        VALUES (CAST(:id AS uuid), 'req', CAST(:client AS uuid), CAST(:inst AS uuid),
                CAST(:cust AS uuid), :action, CAST(:memory AS uuid),
                CAST(:replaced_by AS uuid), :content, :previous)
    """), {"id": row_id, "client": client, "inst": str(uuid.uuid4()),
           "cust": str(uuid.uuid4()), "action": action, "memory": memory,
           "replaced_by": replaced_by, "content": content, "previous": previous})
    return row_id


async def test_a_delete_blanks_the_memorys_rows_and_nothing_else(sessions):
    from synap.cloud.application.memory_forget.erase_copies import _scrub_actions

    client, other_client = str(uuid.uuid4()), str(uuid.uuid4())
    deleted, older, unrelated = (str(uuid.uuid4()) for _ in range(3))

    async with sessions() as s:
        rows = {
            "create": await _add(s, client, "CREATE", deleted, content="Ana lives in Lisbon"),
            "update": await _add(s, client, "UPDATE", deleted, content="Ana lives in Porto",
                                 previous="Ana lives in Lisbon"),
            # `older` was superseded by the deleted memory. The row holds both texts.
            "supersede": await _add(s, client, "SUPERSEDE", older, content="Ana lives in Lisbon",
                                    previous="Ana lives in Faro", replaced_by=deleted),
            "unrelated": await _add(s, client, "CREATE", unrelated, content="Ana likes tea"),
            "other_client": await _add(s, other_client, "CREATE", deleted,
                                       content="another client's row"),
        }
        await s.commit()

        await _scrub_actions(s, SimpleNamespace(client_id=client), [deleted])
        await s.commit()

        result = await s.execute(text("SELECT id::text, content, previous_content FROM memory_actions"))
        after = {r[0]: (r[1], r[2]) for r in result.fetchall()}

    assert after[rows["create"]] == (None, None)
    assert after[rows["update"]] == (None, None)
    # Same rule as forget: a row that links two memories loses both texts. The
    # older memory's own CREATE row, elsewhere, keeps its text.
    assert after[rows["supersede"]] == (None, None)
    assert after[rows["unrelated"]] == ("Ana likes tea", None)
    assert after[rows["other_client"]] == ("another client's row", None)
