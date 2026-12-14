"""Follow-ups to the deferred-supersession review (PR #82).

Two gaps the review flagged in the deferred retirement flow:

1. The echo sweep ran while the replaced rows were still current, so an
   assistant restatement of a replaced value slipped through as a live fact.
   The sweep now treats the queued supersessions' old rows as pending
   retirements — without retiring them early.
2. The coordinator's per-action catch-and-return hid a partial retirement
   from stage 4: the ingest reported completion while the old fact and its
   replacement were both still current. The failed actions now reach stage 4
   and are recorded in the ingest's failures.
"""
import os

os.environ.setdefault("SYNAP_EDITION", "core")

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from synap.cloud.agents.ingestion.models import (
    ExtractedMemory,
    MemoryDestination,
    MemoryType,
    Scope,
)
from synap.cloud.agents.ingestion.models.pipeline import Stage3Output
from synap.cloud.agents.ingestion.pipeline import stage4_organization
from synap.cloud.agents.ingestion.pipeline.stage4_organization import Stage4Organizer
from synap.cloud.agents.ingestion.storage import coordinator as coordinator_module
from synap.cloud.agents.ingestion.storage.coordinator import StorageCoordinator
from synap.tests.agents.ingestion._retire_shim import attach_retire_shim

pytestmark = pytest.mark.asyncio


def _scope() -> Scope:
    return Scope(
        client_id=uuid4(), instance_id=uuid4(),
        customer_id=uuid4(), user_id=uuid4(),
    )


def _mem(content: str, assertion_source=None) -> ExtractedMemory:
    return ExtractedMemory(
        memory_id=uuid4(),
        memory_type=MemoryType.FACTS,
        content=content,
        confidence=0.9,
        destination=MemoryDestination.MEMORIES,
        source_document_id="doc-x",
        assertion_source=assertion_source,
    )


def _action(old_id=None, new_id=None):
    return SimpleNamespace(
        old_memory_id=str(old_id or uuid4()),
        old_memory_content="The user's notification email is old@example.com",
        new_memory_id=str(new_id or uuid4()),
        new_memory_content="The user's notification email is new@example.com",
        reason="user updated their email",
    )


# --- Promise 1: the echo sweep knows about pending retirements -------------


async def test_sweep_forwards_pending_retirement_ids_to_the_lookup(monkeypatch):
    """The pending ids reach the retired-value lookup, so a restatement of a
    value whose replacement has not landed yet is still caught."""
    monkeypatch.setenv("ENABLE_ECHO_GUARD", "true")
    rdbms = MagicMock()
    rdbms.value_retired_for_user = AsyncMock(return_value=False)
    coord = StorageCoordinator.__new__(StorageCoordinator)
    coord._rdbms = rdbms

    pending = {str(uuid4()), str(uuid4())}
    await coord.suppress_retired_value_echoes(
        memories=[_mem("The user's original email is old@example.com",
                       assertion_source="assistant")],
        scope=_scope(),
        pending_retirement_ids=pending,
    )

    assert rdbms.value_retired_for_user.await_count == 1
    sent = rdbms.value_retired_for_user.await_args.kwargs["pending_retirement_ids"]
    assert set(sent) == pending


async def test_sweep_without_pending_sends_no_pending_ids(monkeypatch):
    monkeypatch.setenv("ENABLE_ECHO_GUARD", "true")
    rdbms = MagicMock()
    rdbms.value_retired_for_user = AsyncMock(return_value=False)
    coord = StorageCoordinator.__new__(StorageCoordinator)
    coord._rdbms = rdbms

    await coord.suppress_retired_value_echoes(
        memories=[_mem("The user's original email is old@example.com",
                       assertion_source="assistant")],
        scope=_scope(),
    )

    sent = rdbms.value_retired_for_user.await_args.kwargs["pending_retirement_ids"]
    assert sent == []


async def test_stage4_hands_deferred_old_rows_to_the_sweep(monkeypatch):
    """Replace-plus-restatement batch: the sweep is told which old rows are
    pending retirement, before any of them is retired."""
    organizer, storage, _ = _organizer(monkeypatch, [_action()])
    restatement = _mem("As mentioned, the notification email is old@example.com",
                       assertion_source="assistant")

    await organizer.organize_and_persist(
        stage3_output=Stage3Output(input_id="x", memories=[restatement],
                                   entities=[], relationships=[]),
        scope=_scope(), document_id="doc-x", content=None,
    )

    storage.suppress_retired_value_echoes.assert_awaited_once()
    sent = storage.suppress_retired_value_echoes.await_args.kwargs[
        "pending_retirement_ids"
    ]
    queued_old = {
        a.old_memory_id
        for a in storage.execute_supersessions.await_args.kwargs["actions"]
    }
    assert sent == queued_old
    # Nothing was retired before the replacement's vectors landed.
    storage.execute_supersessions.assert_awaited_once()


# --- Promise 2: failed supersession actions reach stage 4 ------------------


def _supersession_coordinator(rdbms):
    coord = StorageCoordinator.__new__(StorageCoordinator)
    coord._rdbms = rdbms
    attach_retire_shim(rdbms)
    vector = MagicMock()
    vector.delete_memory_vectors = AsyncMock()
    coord._vector = vector
    return coord


async def test_failed_actions_are_collected_and_batch_continues(monkeypatch):
    """The real catch-and-return: the first action's RDBMS write raises, the
    second still retires, and the failed action is handed back."""
    monkeypatch.setattr(coordinator_module, "_invalidate_query_cache", AsyncMock())
    good, bad = _action(), _action()

    rdbms = MagicMock()
    rdbms.insert_memory_action = AsyncMock()
    rdbms.set_deprecated_at = AsyncMock(return_value=True)
    rdbms.insert_memory_link = AsyncMock()

    async def soft_delete(memory_id, superseded_by):
        if memory_id == bad.old_memory_id:
            raise RuntimeError("postgres down")
        return True

    rdbms.soft_delete_memory = AsyncMock(side_effect=soft_delete)
    coord = _supersession_coordinator(rdbms)

    failed = []
    n = await coord.execute_supersessions(
        actions=[bad, good], scope=_scope(),
        failed_actions=failed,
    )

    assert n == 1
    assert [a.old_memory_id for a in failed] == [bad.old_memory_id]
    # The surviving action still retired and deleted its vector.
    rdbms.insert_memory_action.assert_awaited_once()


async def test_stage4_records_failed_supersession_actions(monkeypatch):
    """A partial retirement is no longer reported as a clean ingest: each
    failed action lands in the ingest's failure details."""
    organizer, storage, _ = _organizer(monkeypatch, [_action(), _action()])
    failed_action = _action()

    async def real_contract(**kw):
        # Mimic the coordinator's contract: retire what it can, hand the
        # failures back through the out-list, return the count.
        kw["failed_actions"].append(failed_action)
        return 1

    storage.execute_supersessions = AsyncMock(side_effect=real_contract)

    output = await organizer.organize_and_persist(
        stage3_output=Stage3Output(input_id="x", memories=[_mem("new fact")],
                                   entities=[], relationships=[]),
        scope=_scope(), document_id="doc-x", content=None,
    )

    assert output.partial_failure is True
    assert any(
        failed_action.old_memory_id in d and "not retired" in d
        for d in output.failure_details
    )


# --- shared stage-4 fixture (from test_ku_supersession_deferred) -----------


def _ku_result(supersessions):
    return SimpleNamespace(
        supersessions=supersessions,
        skips=[],
        enrichments=[],
        defers=[],
        deletions=[],
        retraction_sweeps=[],
        subject_candidates=[],
    )


def _organizer(monkeypatch, supersessions):
    """A Stage 4 organizer with every persistence leg mocked out."""
    from contextlib import nullcontext

    monkeypatch.setattr(stage4_organization, "start_span", lambda *a, **k: nullcontext())
    monkeypatch.setattr(
        stage4_organization, "set_current_span_attributes", lambda *a, **k: None
    )
    monkeypatch.setattr(
        stage4_organization.anchor_resolver, "enabled_for", lambda *a, **k: False
    )

    storage = MagicMock()
    storage._embedding = MagicMock()
    storage._embedding.embed_batch = AsyncMock(return_value=[[0.1] * 4])
    storage.persist_rdbms = AsyncMock(return_value=SimpleNamespace(
        memory_ids=[uuid4()], candidate_ids=[], entity_ids=[], knowledge_ids=[],
    ))
    storage.execute_skips = AsyncMock(return_value=0)
    storage.execute_enrichments = AsyncMock(return_value=0)
    storage.suppress_retired_value_echoes = AsyncMock(return_value=[])
    storage.execute_supersessions = AsyncMock(return_value=len(supersessions))

    detector = MagicMock()
    detector.detect_updates = AsyncMock(return_value=_ku_result(supersessions))

    organizer = Stage4Organizer.__new__(Stage4Organizer)
    organizer._config = MagicMock()
    organizer._storage = storage
    organizer._entity_resolver = None
    organizer._session_factory = None
    organizer._knowledge_update_detector = detector
    organizer._hqe_generator = None

    async def _graph_ok(**kw):
        return SimpleNamespace(entity_ids=[], relationship_ids=[])

    async def _vector_ok(**kw):
        # The per-action gate retires an old row only when ITS replacement has
        # a vector, so the mocked leg vectorizes exactly the replacements.
        return SimpleNamespace(
            vector_ids=[a.new_memory_id for a in supersessions]
        )

    def _empty(**fields):
        async def _leg(**kw):
            return SimpleNamespace(**fields)
        return _leg

    organizer._persist_graph_safe = AsyncMock(side_effect=_graph_ok)
    organizer._persist_vector_safe = AsyncMock(side_effect=_vector_ok)
    organizer._persist_entity_vectors_safe = AsyncMock(
        side_effect=_empty(entity_vector_ids=[])
    )
    organizer._persist_triple_vectors_safe = AsyncMock(
        side_effect=_empty(triple_vector_ids=[])
    )
    organizer._persist_chunk_vectors_safe = AsyncMock(
        side_effect=_empty(chunk_vector_ids=[], chunk_count=0)
    )
    organizer._persist_question_vectors_safe = AsyncMock(
        side_effect=_empty(question_vector_ids=[], question_count=0)
    )
    organizer._release_graph_after_write = AsyncMock()
    return organizer, storage, []
