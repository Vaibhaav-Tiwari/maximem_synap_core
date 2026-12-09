"""The SDK delete route tells the truth about the graph (W5, W7).

- Deleting a memory erases its graph support through the lifecycle service and
  reports what changed; a failing graph step gives still_present_in=["graph"]
  and never fully_removed=True.
- An id that is not a memory but a graph edge or entity id is erased as that
  record only, and the live memories that still say it are returned.
- The client's query cache is dropped.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from synap.cloud.application.sdk_api import sdk_memories
from synap.cloud.application.sdk_api.sdk_auth import SDKAuthContext


class FakeResult:
    def __init__(self, row=None, scalar=0):
        self._row, self._scalar = row, scalar

    def fetchone(self):
        return self._row

    def fetchall(self):
        # The route reads which memories the deleted one had superseded
        # (graph undo); none here.
        return []

    def scalar(self):
        return self._scalar


class FakeSession:
    def __init__(self, row, fail_on=None):
        self.row = row
        self.sql = []
        self.calls = []  # (sql, params, commits before it)
        self.commits = 0
        self.fail_on = fail_on

    async def execute(self, stmt, params=None):
        sql = str(stmt)
        self.sql.append(sql)
        self.calls.append((sql, params, self.commits))
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("database unavailable")
        if "SELECT content, memory_type" in sql:
            return FakeResult(self.row)
        return FakeResult(None, 0)

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks = getattr(self, "rollbacks", 0) + 1


class FakeLifecycle:
    def __init__(self, fail=False, erased=None):
        self.release_calls, self.erase_calls = [], []
        self.fail, self.erased = fail, erased

    async def release(self, scope, memory_ids, *, mode, reason, superseded_by=None,
                      redact=False, restore_ids=None):
        self.release_calls.append(dict(ids=list(memory_ids), mode=mode, reason=reason,
                                       redact=redact))
        if self.fail:
            raise RuntimeError("neo4j unavailable")
        return SimpleNamespace(edges_pruned=0, edges_retired=0, edges_deleted=1,
                               nodes_pruned=0, nodes_retired=0, nodes_deleted=1)

    async def erase_record(self, scope, record_id, *, namespaces=None):
        """`self.erased` lives in namespace `self.erased_ns` (None = anywhere)."""
        self.erase_calls.append(record_id)
        self.namespaces_asked = list(namespaces or [])
        ns = getattr(self, "erased_ns", None)
        if ns is not None and ns not in self.namespaces_asked:
            return None
        return self.erased


class FakeVector:
    async def delete_memory_vectors(self, memory_ids, scope):
        return None


@pytest.fixture
def wired(monkeypatch):
    monkeypatch.setenv("SYNAP_GRAPH_LIFECYCLE", "true")
    state = SimpleNamespace(lifecycle=FakeLifecycle(), cache=[], legacy=[])

    class LegacyGraph:
        async def soft_delete_memory_from_edges(self, memory_id, scope, redact=False):
            state.legacy.append(memory_id)
            return 0

    from synap.cloud.application.shared import providers as providers_mod
    monkeypatch.setattr(providers_mod, "get_cached_providers",
                        lambda: {"vector": FakeVector(), "graph": LegacyGraph()})
    monkeypatch.setattr(sdk_memories, "_graph_lifecycle", lambda g: state.lifecycle)

    async def fake_invalidate(client_id):
        state.cache.append(client_id)
        return True

    monkeypatch.setattr(sdk_memories, "_invalidate_query_cache", fake_invalidate)

    async def no_propagation(*a, **k):
        return None

    from synap.cloud.shared import edition
    monkeypatch.setattr(edition, "acall", no_propagation)

    # Outbox: record order against the session's commits.
    state.events, state.completed = [], []

    async def fake_enqueue(session, scope, memory_ids, *, op, reason, restore_ids=None):
        state.events.append(("enqueue", op, reason, list(memory_ids), session.commits))
        return ["row-1"]

    async def fake_complete(row_ids):
        state.completed.extend(row_ids)

    monkeypatch.setattr(sdk_memories, "_enqueue_graph", fake_enqueue)
    monkeypatch.setattr(sdk_memories, "_complete_graph_rows", fake_complete)

    # The B2C contract has its own tests (scoping/test_b2c_contract.py); here
    # the instance is not B2C.
    async def no_b2c(*a, **k):
        return None
    monkeypatch.setattr(sdk_memories, "_b2c_check", no_b2c)
    return state


def _auth():
    return SDKAuthContext(client_id=str(uuid.uuid4()), instance_id="inst_x",
                          credential_id=uuid.uuid4(), correlation_id="")


def _row():
    return SimpleNamespace(content="I work at Acme Corp", memory_type="fact",
                           customer_id=uuid.uuid4(), user_id=uuid.uuid4(),
                           source_document_id=None)


async def test_delete_erases_graph_support_and_reports_it(wired):
    mid = str(uuid.uuid4())
    session = FakeSession(_row())
    answer = await sdk_memories.delete_memory(mid, _auth(), session)
    assert wired.lifecycle.release_calls == [dict(ids=[mid], mode="erase", reason="deleted",
                                                  redact=False)]
    assert wired.legacy == []  # the copied-text helper no longer decides
    assert answer.kind == "memory"
    assert answer.fully_removed is True
    assert answer.graph_released.edges_deleted == 1
    assert answer.graph_released.nodes_deleted == 1
    # Postgres delete committed before the graph erase; cache dropped.
    assert session.commits >= 1
    assert len(wired.cache) == 1
    # Outbox row written in the delete's transaction (before its commit) and
    # marked done after the inline graph step.
    assert wired.events == [("enqueue", "erase", "deleted", [mid], 0)]
    assert wired.completed == ["row-1"]


async def test_graph_failure_is_reported_never_fully_removed(wired):
    wired.lifecycle.fail = True
    answer = await sdk_memories.delete_memory(str(uuid.uuid4()), _auth(), FakeSession(_row()))
    assert answer.still_present_in == ["graph"]
    assert answer.fully_removed is False
    assert answer.graph_released is None
    # The outbox row stays pending for the drain worker.
    assert len(wired.events) == 1 and wired.completed == []


async def test_delete_by_graph_edge_id_erases_record_and_reports_assertors(wired, monkeypatch):
    edge_id = str(uuid.uuid4())
    m_live, m_dead = str(uuid.uuid4()), str(uuid.uuid4())
    wired.lifecycle.erased = SimpleNamespace(kind="relationship", memory_ids=[m_live, m_dead],
                                             edges_deleted=1, nodes_deleted=0)
    from synap.cloud.shared import memory_liveness

    async def rows(ids, session=None):
        return {m_live: SimpleNamespace(alive=True)}

    monkeypatch.setattr(memory_liveness, "load_supporter_rows", rows)
    monkeypatch.setattr(memory_liveness, "is_alive", lambda r: r is not None)

    answer = await sdk_memories.delete_memory(edge_id, _auth(), FakeSession(None))
    assert wired.lifecycle.erase_calls == [edge_id]
    assert wired.lifecycle.release_calls == []  # nothing else released
    assert answer.kind == "relationship"
    assert answer.still_asserted_by == [m_live]
    assert answer.fully_removed is False
    assert answer.graph_released.edges_deleted == 1
    assert len(wired.cache) == 1


async def test_unknown_id_is_still_404(wired):
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as err:
        await sdk_memories.delete_memory(str(uuid.uuid4()), _auth(), FakeSession(None))
    assert err.value.status_code == 404


async def test_update_retires_old_support_with_reason_updated(wired, monkeypatch):
    mid = str(uuid.uuid4())

    class UpdSession(FakeSession):
        async def execute(self, stmt, params=None):
            sql = str(stmt)
            if "SELECT content, customer_id" in sql:
                return FakeResult(SimpleNamespace(
                    content="old", customer_id=uuid.uuid4(), user_id=uuid.uuid4(),
                    memory_type="fact", confidence=0.9, category=None, subcategory=None))
            return FakeResult(None, 0)

    async def fake_get(memory_id, auth, session):
        return {"id": memory_id}

    monkeypatch.setattr(sdk_memories, "get_memory", fake_get)
    req = sdk_memories.UpdateMemoryRequest(document="I now work at Globex", merge_strategy="replace")
    await sdk_memories.update_memory(mid, req, _auth(), UpdSession(None))
    assert wired.lifecycle.release_calls == [dict(ids=[mid], mode="retire", reason="updated",
                                                  redact=False)]
    assert len(wired.cache) == 1
    assert wired.events == [("enqueue", "retire", "updated", [mid], 0)]
    assert wired.completed == ["row-1"]


async def test_user_cannot_erase_a_customer_level_record(wired, monkeypatch):
    """Security: a user-scope caller passing the id of an edge in the customer's
    shared graph gets 404, and only the user's own graph is searched."""
    from fastapi import HTTPException

    monkeypatch.setenv("SYNAP_GRAPH_PER_SCOPE", "true")
    client, customer, user = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    user_scope = SimpleNamespace(client_id=client, instance_id="inst_x", customer_id=customer,
                                 user_id=user, scope_level="user", chain=None)

    async def resolve(auth, user_id, customer_id, scope_path=None):
        return user_scope

    monkeypatch.setattr(sdk_memories, "_resolve_scope", resolve)
    wired.lifecycle.erased = SimpleNamespace(kind="relationship", memory_ids=[],
                                             edges_deleted=1, nodes_deleted=0)
    wired.lifecycle.erased_ns = str(customer)  # the edge is customer-level

    with pytest.raises(HTTPException) as err:
        await sdk_memories.delete_memory(str(uuid.uuid4()), _auth(), FakeSession(None),
                                         customer_id="acme", user_id="u1")
    assert err.value.status_code == 404
    assert str(customer) not in wired.lifecycle.namespaces_asked
    assert str(client) not in wired.lifecycle.namespaces_asked
    assert str(user) in wired.lifecycle.namespaces_asked

    # The same caller CAN erase a record in its own graph.
    wired.lifecycle.erased_ns = str(user)
    answer = await sdk_memories.delete_memory(str(uuid.uuid4()), _auth(), FakeSession(None),
                                              customer_id="acme", user_id="u1")
    assert answer.kind == "relationship" and answer.fully_removed is True


async def test_graph_id_delete_refused_when_service_cannot_limit_namespaces(wired):
    class OldLifecycle:
        async def erase_record(self, scope, record_id):
            raise AssertionError("must not search readable namespaces")

    import synap.cloud.application.sdk_api.sdk_memories as m
    m_lc = OldLifecycle()
    orig = m._graph_lifecycle
    m._graph_lifecycle = lambda g: m_lc
    try:
        from fastapi import HTTPException
        with pytest.raises(HTTPException):
            await sdk_memories.delete_memory(str(uuid.uuid4()), _auth(), FakeSession(None))
    finally:
        m._graph_lifecycle = orig


async def test_real_service_erases_only_in_the_callers_write_graph(wired, monkeypatch):
    """With the real GraphLifecycle (fake adapter): a user reaches its own edge,
    never the same id in the customer's shared graph."""
    from synap.cloud.agents.ingestion.storage.graph_lifecycle import GraphLifecycle

    monkeypatch.setenv("SYNAP_GRAPH_PER_SCOPE", "true")
    client, customer, user = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    user_scope = SimpleNamespace(client_id=client, instance_id="inst_x", customer_id=customer,
                                 user_id=user, scope_level="user", chain=None)

    async def resolve(auth, user_id, customer_id, scope_path=None):
        return user_scope

    class Adapter:
        def __init__(self, holder_ns):
            self.holder_ns, self.asked = holder_ns, []

        def erase_records(self, ns, edge_ids, node_ids):
            self.asked.append(ns)
            if ns != self.holder_ns:
                return {"records": [], "deleted_edges": [], "deleted_nodes": []}
            return {"records": [{"kind": "edge", "id": edge_ids[0], "memory_ids": []}],
                    "deleted_edges": [{"id": edge_ids[0]}], "deleted_nodes": []}

    monkeypatch.setattr(sdk_memories, "_resolve_scope", resolve)
    from fastapi import HTTPException

    shared = Adapter(str(customer))
    monkeypatch.setattr(sdk_memories, "_graph_lifecycle", lambda g: GraphLifecycle(shared))
    with pytest.raises(HTTPException) as err:
        await sdk_memories.delete_memory(str(uuid.uuid4()), _auth(), FakeSession(None),
                                         customer_id="acme", user_id="u1")
    assert err.value.status_code == 404 and shared.asked == [str(user)]

    own = Adapter(str(user))
    monkeypatch.setattr(sdk_memories, "_graph_lifecycle", lambda g: GraphLifecycle(own))
    answer = await sdk_memories.delete_memory(str(uuid.uuid4()), _auth(), FakeSession(None),
                                              customer_id="acme", user_id="u1")
    assert answer.kind == "relationship" and answer.graph_released.edges_deleted == 1


# Issue #11: a deleted memory's text must not stay in the audit log, where the
# memory browser serves it. Forget already blanks these rows; delete (and
# retention, which goes through this route) did not.

def _audit_scrubs(session, memory_id):
    return [(sql, params, commits) for sql, params, commits in session.calls
            if "UPDATE memory_actions" in sql and memory_id in (params or {}).get("ids", [])]


async def test_delete_blanks_the_memorys_text_in_the_audit_log(wired):
    mid = str(uuid.uuid4())
    session = FakeSession(_row())

    answer = await sdk_memories.delete_memory(mid, _auth(), session)

    scrubs = _audit_scrubs(session, mid)
    assert len(scrubs) == 1
    sql, params, commits_before = scrubs[0]
    assert "content = NULL" in sql and "previous_content = NULL" in sql
    # Committed: a later commit than the one the scrub ran after.
    assert session.commits > commits_before
    assert answer.fully_removed is True


async def test_the_delete_audit_row_does_not_keep_the_text(wired, monkeypatch):
    from synap.cloud.agents.ingestion.storage import sqlalchemy_rdbms_wrapper as wrapper
    written = []

    async def capture(self, **kwargs):
        written.append(kwargs)

    monkeypatch.setattr(wrapper.SQLAlchemyRDBMSWrapper, "insert_memory_action", capture)
    auth = SDKAuthContext(client_id=str(uuid.uuid4()), instance_id="inst_x",
                          credential_id=uuid.uuid4(), correlation_id="req-1")

    await sdk_memories.delete_memory(str(uuid.uuid4()), auth, FakeSession(_row()))

    assert [w["action"] for w in written] == ["DELETE"]
    assert written[0]["previous_content"] is None
    assert written[0]["content"] is None
    assert "I work at Acme Corp" not in repr(written)


async def test_a_failed_audit_scrub_is_reported_not_hidden(wired):
    session = FakeSession(_row(), fail_on="UPDATE memory_actions")

    answer = await sdk_memories.delete_memory(str(uuid.uuid4()), _auth(), session)

    assert "audit log" in answer.still_present_in
    assert answer.fully_removed is False
    # The session is usable again for the cleanup steps after it.
    assert session.rollbacks == 1


class _Rows:
    """`memories` and `memory_actions` for one memory, shared by the PATCH and
    DELETE sessions below so their statements interleave on the same rows."""

    def __init__(self, memory_id):
        self.memories = {memory_id}
        self.audit = [dict(action="CREATE", memory_id=memory_id, replaced_by=None,
                           content="I work at Acme Corp", previous_content=None)]

    def text_of(self, memory_id):
        return [(r["content"], r["previous_content"]) for r in self.audit
                if memory_id in (r["memory_id"], r["replaced_by"])
                and (r["content"] or r["previous_content"])]


class _RowsSession(FakeSession):
    def __init__(self, rows, row):
        super().__init__(row)
        self.rows = rows

    async def execute(self, stmt, params=None):
        sql, params = str(stmt), params or {}
        self.sql.append(sql)
        self.calls.append((sql, params, self.commits))
        mid = params.get("memory_id")
        if "SELECT content, customer_id" in sql or "SELECT content, memory_type" in sql:
            return FakeResult(self.row if mid in self.rows.memories else None)
        if "SELECT 1 FROM memories" in sql:
            return FakeResult(object() if mid in self.rows.memories else None)
        if "DELETE FROM memories" in sql:
            self.rows.memories.discard(mid)
        if "UPDATE memory_actions" in sql:
            ids = set(params["ids"])
            for r in self.rows.audit:
                if r["memory_id"] in ids or r["replaced_by"] in ids:
                    r["content"] = r["previous_content"] = None
        return FakeResult(None, 0)


def _patch_setup(wired, monkeypatch, rows):
    from synap.cloud.agents.ingestion.storage import sqlalchemy_rdbms_wrapper as wrapper

    async def write_audit(self, **kw):
        rows.audit.append(dict(action=kw["action"], memory_id=kw["memory_id"],
                               replaced_by=kw.get("replaced_by_memory_id"),
                               content=kw["content"], previous_content=kw["previous_content"]))

    async def fake_get(memory_id, auth, session):
        return {"id": memory_id}

    monkeypatch.setattr(wrapper.SQLAlchemyRDBMSWrapper, "insert_memory_action", write_audit)
    monkeypatch.setattr(sdk_memories, "get_memory", fake_get)
    row = SimpleNamespace(content="I work at Acme Corp", memory_type="fact", confidence=0.9,
                          category=None, subcategory=None, source_document_id=None,
                          customer_id=uuid.uuid4(), user_id=uuid.uuid4())
    auth = SDKAuthContext(client_id=str(uuid.uuid4()), instance_id="inst_x",
                          credential_id=uuid.uuid4(), correlation_id="req-1")
    req = sdk_memories.UpdateMemoryRequest(document="I now work at Globex",
                                           merge_strategy="replace")
    return row, auth, req


async def test_a_delete_during_a_patch_leaves_no_text_in_the_audit_log(wired, monkeypatch):
    # PATCH commits the edit, then spends time on embeddings and the graph,
    # then writes its UPDATE row with the old and new text. A delete that
    # finishes in that window has already blanked the rows it could see.
    mid = str(uuid.uuid4())
    rows = _Rows(mid)
    row, auth, req = _patch_setup(wired, monkeypatch, rows)
    graph_step = wired.lifecycle.release

    async def slow_graph_step(scope, memory_ids, *, mode, reason, **kw):
        if mode == "retire":  # the PATCH's graph step: the delete lands here
            answer = await sdk_memories.delete_memory(mid, auth, _RowsSession(rows, row))
            assert answer.fully_removed is True
        return await graph_step(scope, memory_ids, mode=mode, reason=reason, **kw)

    monkeypatch.setattr(wired.lifecycle, "release", slow_graph_step)

    await sdk_memories.update_memory(mid, req, auth, _RowsSession(rows, row))

    assert rows.memories == set()
    assert [r["action"] for r in rows.audit] == ["CREATE", "DELETE", "UPDATE"]
    assert rows.text_of(mid) == []


async def test_a_patch_with_no_delete_keeps_its_audit_text(wired, monkeypatch):
    mid = str(uuid.uuid4())
    rows = _Rows(mid)
    row, auth, req = _patch_setup(wired, monkeypatch, rows)

    await sdk_memories.update_memory(mid, req, auth, _RowsSession(rows, row))

    assert ("I now work at Globex", "I work at Acme Corp") in rows.text_of(mid)
