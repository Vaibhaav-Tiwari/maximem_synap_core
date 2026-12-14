"""KU retirement is deferred until the document's own vectors are on disk.

Issue #16: the detection block used to call execute_supersessions the moment
the classifier returned SUPERSEDE — before the replacement memory's vector
persist had run. A vector-upsert outage in the persist gather then produced
permanent data loss: the old fact was already retired (gone from retrieval)
and the replacement never got a vector, so the fact vanished outright.

Now the retirement is queued in the detection block and executed only after
the persist gather, and only when the vector leg succeeded. On a vector
failure the old memories keep serving, and the loss does NOT self-heal: the
same content inside the 7-day content-hash idempotency window is
short-circuited before detection runs, and the vector failure is reported
as a partial failure, not retried.

The gate is per action, not per batch: each old memory may retire only when
ITS replacement has a vector on disk (or IS a merged record the merge leg
persisted). A batch-level success that skipped one memory must not retire
that memory's old row.
"""
import os

# This repository is Synap Core: the manager, Stage 4 and the start-up check
# load Core's prompt pack and hooks only when the edition says so.
os.environ.setdefault("SYNAP_EDITION", "core")

from contextlib import nullcontext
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
from synap.cloud.agents.ingestion.pipeline.knowledge_update import SupersessionAction
from synap.cloud.agents.ingestion.pipeline.stage4_organization import Stage4Organizer
from synap.cloud.agents.ingestion.storage.coordinator import StorageCoordinator
from synap.tests.agents.ingestion._retire_shim import attach_retire_shim

pytestmark = pytest.mark.asyncio


def _scope() -> Scope:
    return Scope(
        client_id=uuid4(), instance_id=uuid4(),
        customer_id=uuid4(), user_id=uuid4(),
    )


def _mem(content: str) -> ExtractedMemory:
    return ExtractedMemory(
        memory_id=uuid4(),
        memory_type=MemoryType.FACTS,
        content=content,
        confidence=0.9,
        destination=MemoryDestination.MEMORIES,
        source_document_id="doc-x",
        entities_mentioned=[],
    )


def _action() -> SupersessionAction:
    """A real action: the deferred block reads new_memory_id off every
    action it gates, so a bare object() would hide an AttributeError and
    pass vacuously."""
    return SupersessionAction(
        old_memory_id=str(uuid4()),
        old_memory_content="The user's notification email is casey@old.example.com",
        new_memory_id=str(uuid4()),
        new_memory_content="The user's notification email is casey@new.example.com",
        reason="updates the domain of the user's notification email address",
        memory_type="facts",
        new_memory_source_span="User: my notification email is casey@new.example.com now",
    )


def _ku_result(supersessions, enrichments=()):
    return SimpleNamespace(
        supersessions=supersessions,
        skips=[],
        enrichments=list(enrichments),
        defers=[],
        deletions=[],
        retraction_sweeps=[],
        subject_candidates=[],
    )


def _organizer(monkeypatch, supersessions, vector_exc=None, supersede_exc=None,
               vector_ids=None):
    """A Stage 4 organizer with every persistence leg mocked out.

    Returns (organizer, storage, order) where ``order`` records the sequence
    of vector-persist completion vs. supersession execution.

    ``vector_ids`` pins what the vector leg reports. By default the leg
    vectorizes exactly the replacements, so every gated action is driveable;
    pass a narrower list (or []) to exercise the per-action gate.
    """
    monkeypatch.setattr(stage4_organization, "start_span", lambda *a, **k: nullcontext())
    monkeypatch.setattr(
        stage4_organization, "set_current_span_attributes", lambda *a, **k: None
    )
    monkeypatch.setattr(
        stage4_organization.anchor_resolver, "enabled_for", lambda *a, **k: False
    )

    order = []

    storage = MagicMock()
    storage._embedding = MagicMock()
    storage._embedding.embed_batch = AsyncMock(return_value=[[0.1] * 4])
    storage.persist_rdbms = AsyncMock(return_value=SimpleNamespace(
        memory_ids=[uuid4()], candidate_ids=[], entity_ids=[], knowledge_ids=[],
    ))
    storage.execute_skips = AsyncMock(return_value=0)
    storage.execute_enrichments = AsyncMock(return_value=0)
    storage.suppress_retired_value_echoes = AsyncMock(return_value=[])
    storage.execute_supersessions = AsyncMock(
        side_effect=supersede_exc if supersede_exc else lambda **kw: order.append("superseded") or 1
    )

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
        order.append("vector")
        if vector_ids is not None:
            return SimpleNamespace(vector_ids=list(vector_ids))
        return SimpleNamespace(
            vector_ids=[a.new_memory_id for a in supersessions]
        )

    async def _vector_down(**kw):
        order.append("vector")
        raise vector_exc or Exception("vector store down")

    def _empty(**fields):
        async def _leg(**kw):
            return SimpleNamespace(**fields)
        return _leg

    organizer._persist_graph_safe = AsyncMock(side_effect=_graph_ok)
    organizer._persist_vector_safe = AsyncMock(
        side_effect=_vector_down if vector_exc else _vector_ok
    )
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
    return organizer, storage, order


async def _run(organizer):
    return await organizer.organize_and_persist(
        stage3_output=Stage3Output(
            input_id="x", memories=[_mem("new fact")], entities=[], relationships=[],
        ),
        scope=_scope(), document_id="doc-x", content=None,
    )


def _real_storage():
    """A StorageCoordinator built with __new__: real persist_vector and
    execute_supersessions, doubles for everything those touch."""
    rdbms = MagicMock()
    rdbms.soft_delete_memory = AsyncMock(return_value=True)
    rdbms.set_deprecated_at = AsyncMock(return_value=True)
    rdbms.insert_memory_link = AsyncMock()
    rdbms.insert_memory_action = AsyncMock()
    attach_retire_shim(rdbms)

    vector = MagicMock()
    vector.delete_memory_vectors = AsyncMock()

    coord = StorageCoordinator.__new__(StorageCoordinator)
    coord._rdbms = rdbms
    coord._vector = vector
    coord._embedding = MagicMock()
    coord._embedding.embed_batch = AsyncMock(return_value=[[0.1] * 4])
    coord.persist_rdbms = AsyncMock(return_value=SimpleNamespace(
        memory_ids=[str(uuid4())], candidate_ids=[], entity_ids=[], knowledge_ids=[],
    ))
    coord.execute_skips = AsyncMock(return_value=0)
    coord.execute_enrichments = AsyncMock(return_value=0)
    coord.suppress_retired_value_echoes = AsyncMock(return_value=[])
    return coord, rdbms, vector


# ---------------------------------------------------------------------------
# The original deferral contract: batch-level vector failure keeps every old
# memory serving.
# ---------------------------------------------------------------------------

async def test_vector_failure_keeps_old_memories_serving(monkeypatch):
    """The vector leg failed: the queued retirement must never run."""
    action = _action()
    organizer, storage, order = _organizer(
        monkeypatch, [action], vector_exc=Exception("boom")
    )

    output = await _run(organizer)

    storage.execute_supersessions.assert_not_awaited()
    assert output.partial_failure is True
    assert any("supersession deferred" in d for d in output.failure_details)


async def test_vector_success_retires_after_persist(monkeypatch):
    """The vector leg succeeded: retirement runs, and only after the persist."""
    action = _action()
    organizer, storage, order = _organizer(monkeypatch, [action])

    output = await _run(organizer)

    storage.execute_supersessions.assert_awaited_once()
    assert storage.execute_supersessions.await_args.kwargs["actions"] == [action]
    assert order == ["vector", "superseded"]
    assert output.partial_failure is False


async def test_supersession_failure_is_non_fatal(monkeypatch):
    """A failing retirement must not fail the persist: the old memories keep
    serving and the failure is recorded, same as every other KU leg."""
    organizer, storage, order = _organizer(
        monkeypatch, [_action()], supersede_exc=Exception("retire down")
    )

    output = await _run(organizer)

    storage.execute_supersessions.assert_awaited_once()
    assert output.partial_failure is True
    assert any("knowledge_update supersession" in d for d in output.failure_details)
    # The vector leg itself succeeded — its ids are still reported.
    assert output.vector_ids


async def test_no_detection_no_retirement(monkeypatch):
    """Without a detector (or with no memories) nothing is queued or executed."""
    organizer, storage, order = _organizer(monkeypatch, [_action()])
    organizer._knowledge_update_detector = None

    output = await _run(organizer)

    storage.execute_supersessions.assert_not_awaited()
    assert order == ["vector"]
    assert output.partial_failure is False


# ---------------------------------------------------------------------------
# The per-action gate (review follow-up on #82): a batch-level success can
# still have skipped individual memories, so each action is gated on its own
# replacement's vector.
# ---------------------------------------------------------------------------

async def test_only_vectorized_replacements_retire(monkeypatch):
    """Two queued retirements, one replacement vectorized: only that old
    memory retires; the other keeps serving and the gap is surfaced."""
    vectorized, stranded = _action(), _action()
    organizer, storage, order = _organizer(
        monkeypatch, [vectorized, stranded], vector_ids=[vectorized.new_memory_id]
    )

    output = await _run(organizer)

    storage.execute_supersessions.assert_awaited_once()
    assert storage.execute_supersessions.await_args.kwargs["actions"] == [vectorized]
    assert output.partial_failure is True
    assert any(
        stranded.new_memory_id in d and "has no persisted vector" in d
        for d in output.failure_details
    )


async def test_empty_vector_batch_keeps_every_old_memory(monkeypatch):
    """The vector leg ran but stored nothing (e.g. the vector store is
    unavailable): no replacement is on disk, so nothing may retire."""
    actions = [_action(), _action()]
    organizer, storage, order = _organizer(monkeypatch, actions, vector_ids=[])

    output = await _run(organizer)

    storage.execute_supersessions.assert_not_awaited()
    assert output.partial_failure is True
    assert sum("has no persisted vector" in d for d in output.failure_details) == 2


async def test_merged_replacement_counts_as_vectorized(monkeypatch):
    """A replacement that landed as a merged record never enters the memory
    vector batch — the merge leg persisted it under a FRESH uuid, and the
    queued action still points at the contributor id it absorbed. The old
    row must still retire, gated on the merged record's contributors, not
    on the (empty) vector batch."""
    action = _action()
    organizer, storage, order = _organizer(
        monkeypatch, [action], vector_ids=[],
        # the merge leg, not the vector batch, persisted the replacement
    )
    monkeypatch.setenv("ENABLE_KU_MERGE_SYNTHESIS", "true")
    merge = SimpleNamespace(contributor_memory_ids=[str(uuid4())])
    organizer._knowledge_update_detector.detect_updates = AsyncMock(
        return_value=_ku_result([action], enrichments=[SimpleNamespace()])
    )
    organizer._knowledge_update_detector.synthesize_merges = AsyncMock(
        return_value=[merge]
    )
    organizer._attach_metadata_to_merges = AsyncMock(return_value=[merge])
    # Realistic execute_merges return: the merged row gets a fresh uuid
    # (execute_merges mints one per cluster) and is only returned after its
    # merged vector landed in ChromaDB. The action's replacement is the
    # CONTRIBUTOR absorbed into that fresh row — never the merged id itself.
    storage.execute_merges = AsyncMock(return_value=[{
        "memory_id": str(uuid4()),
        "content": "merged content",
        "contributor_memory_ids": [action.new_memory_id],
    }])

    output = await _run(organizer)

    storage.execute_supersessions.assert_awaited_once()
    assert storage.execute_supersessions.await_args.kwargs["actions"] == [action]
    assert output.partial_failure is False


async def test_merged_record_does_not_vouch_for_unrelated_replacements(monkeypatch):
    """A merged record vectorizes only its own contributors. An old memory
    whose replacement was neither vectorized nor absorbed by the merge
    keeps serving."""
    action = _action()
    organizer, storage, order = _organizer(monkeypatch, [action], vector_ids=[])
    monkeypatch.setenv("ENABLE_KU_MERGE_SYNTHESIS", "true")
    merge = SimpleNamespace(contributor_memory_ids=[str(uuid4())])
    organizer._knowledge_update_detector.detect_updates = AsyncMock(
        return_value=_ku_result([action], enrichments=[SimpleNamespace()])
    )
    organizer._knowledge_update_detector.synthesize_merges = AsyncMock(
        return_value=[merge]
    )
    organizer._attach_metadata_to_merges = AsyncMock(return_value=[merge])
    storage.execute_merges = AsyncMock(return_value=[{
        "memory_id": str(uuid4()),
        "content": "merged content",
        "contributor_memory_ids": [str(uuid4())],  # not this action's replacement
    }])

    output = await _run(organizer)

    storage.execute_supersessions.assert_not_awaited()
    assert output.partial_failure is True
    assert any(
        action.new_memory_id in d and "has no persisted vector" in d
        for d in output.failure_details
    )


# ---------------------------------------------------------------------------
# Real-coordinator tests: the mocked-leg tests above cannot see inside the
# coordinator, so the failure modes the review called out get one test each
# against the real code path.
# ---------------------------------------------------------------------------

async def test_real_coordinator_vector_unavailable_keeps_old_memories(monkeypatch):
    """With no vector store, coordinator.persist_vector returns an EMPTY
    batch instead of raising. The old regression: a batch-level check saw a
    non-exception result and retired the old row anyway, losing the fact.
    The per-action gate must keep the old memory serving."""
    action = _action()
    organizer, storage, order = _organizer(monkeypatch, [action])
    coord, rdbms, vector = _real_storage()
    coord._vector = None  # vector store unavailable
    organizer._storage = coord
    # Rebind the REAL vector leg: it now runs the coordinator's persist_vector,
    # which returns VectorPersistResult(vector_ids=[]) instead of raising.
    organizer._persist_vector_safe = Stage4Organizer._persist_vector_safe.__get__(organizer)

    output = await _run(organizer)

    rdbms.soft_delete_memory.assert_not_awaited()
    assert output.partial_failure is True
    assert any(
        action.new_memory_id in d and "has no persisted vector" in d
        for d in output.failure_details
    )


async def test_real_coordinator_vector_upsert_raises_keeps_old_memories(monkeypatch):
    """A vector upsert that RAISES (not the empty-batch case above): the
    retry wrapper gives up, the persist gather captures the exception and
    the gate keeps the old memory serving."""
    action = _action()
    organizer, storage, order = _organizer(monkeypatch, [action])
    coord, rdbms, vector = _real_storage()
    # A non-transient error breaks out of the retry loop immediately; the
    # empty delay schedule keeps the test fast either way.
    monkeypatch.setenv("SYNAP_VECTOR_WRITE_RETRY_DELAYS", "")
    coord._vector = MagicMock()
    coord._vector.ensure_namespace = AsyncMock()
    coord._vector.upsert_memories_batch = AsyncMock(
        side_effect=ValueError("chroma write failed")
    )
    organizer._storage = coord
    # Rebind the REAL vector leg so the raise travels the production path:
    # persist_vector raises, _with_vector_retry re-raises, the gather turns
    # it into a captured exception.
    organizer._persist_vector_safe = Stage4Organizer._persist_vector_safe.__get__(organizer)

    output = await _run(organizer)

    rdbms.soft_delete_memory.assert_not_awaited()
    assert output.partial_failure is True
    assert any(
        "supersession deferred" in d and "vector persistence" in d
        for d in output.failure_details
    )


async def test_sibling_sweep_failure_is_surfaced(monkeypatch):
    """A sibling sweep that raises after a successful pair retirement must
    reach the ingest's failures — not be swallowed by the per-action catch
    (which would report a clean retirement) and not mark the action failed
    (the pair DID retire)."""
    action = _action()
    organizer, storage, order = _organizer(monkeypatch, [action])
    coord, rdbms, vector = _real_storage()
    organizer._storage = coord
    monkeypatch.setenv("SYNAP_KU_VALUE_SIBLING_SWEEP", "true")

    real_exec = StorageCoordinator.execute_supersessions
    captured = {}

    async def spy(self, **kw):
        captured.update(kw)
        return await real_exec(self, **kw)

    monkeypatch.setattr(StorageCoordinator, "execute_supersessions", spy)
    monkeypatch.setattr(
        StorageCoordinator, "_sweep_value_siblings",
        AsyncMock(side_effect=Exception("sweep down")),
    )

    output = await _run(organizer)

    # The pair retired: one audit row, and the action is NOT in failed_actions.
    assert rdbms.insert_memory_action.await_count == 1
    assert captured["failed_actions"] == []
    # The sweep failure surfaced on the dedicated list, and stage 4 recorded it.
    assert captured["failed_sweeps"] == [action]
    assert output.partial_failure is True
    assert any("sibling sweep" in d for d in output.failure_details)
