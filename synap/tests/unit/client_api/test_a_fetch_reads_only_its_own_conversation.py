"""Issue #28: a context fetch serves a conversation's summary and recent turns
only to the person the conversation belongs to.

The short-term block of a fetch is read by conversation id alone: the stored
compaction, the raw Redis buffer and the L2 copy of both. `user/fetch`,
`customer/fetch` and `client/fetch` all pass the caller's `conversation_id`
straight through, so naming someone else's conversation returned their summary
and their turns. These tests drive `fetch_short_term_context` itself, with real
scope resolution, and fake only the stores underneath it.
"""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from synap.cloud.application.client_api import retrieval_manager as rm
from synap.cloud.application.client_api.retrieval_manager import (
    CacheKeyGenerator,
    RetrievalManager,
)
from synap.cloud.application.compaction.models import ConversationMessage
from synap.cloud.shared.conversation_id_norm import coerce_conversation_id
from synap.cloud.shared.scope import (
    build_scope_with_maca,
    build_scope_with_maca_mapped,
    parse_or_deterministic_uuid,
)


CLIENT = "client-1"
INSTANCE = "inst-1"
CONVERSATION = "chat-1"   # the kind of id two apps both pick
OWNER = "eli"
OWNER_CUSTOMER = "acme"
SECRET_TURN = "My locker code is 4471."
SECRET_SUMMARY = "Eli shared his locker code, 4471."
OWN_ITEM = object()       # a short-term vector item of the caller's own


@pytest.fixture(autouse=True)
def isolation(monkeypatch):
    """The instance's isolation, B2B unless a test says otherwise."""
    mode = {"value": "strict"}

    async def _isolation(instance_id, maca_scoping=None):
        return mode["value"]

    # raising=False so this file also runs against the code before the fix,
    # which did not import it.
    monkeypatch.setattr(
        rm, "effective_user_context_isolation", _isolation, raising=False,
    )
    return mode


class FakeRedis:
    def __init__(self):
        self.store = {}

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, ex=None):
        self.store[key] = value

    async def delete(self, key):
        return 1 if self.store.pop(key, None) is not None else 0


class FakePostgres:
    """The `conversation` table, keyed the way the tracker writes it: the
    coerced conversation id, and the caller's instance, user and customer ids
    exactly as they were sent."""

    def __init__(self, rows=(), fail=False):
        self.rows = list(rows)
        self.fail = fail

    async def fetch_all(self, sql, params):
        if self.fail:
            raise ConnectionError("postgres is down")
        assert "FROM conversation" in sql
        return [
            {"user_id": r["user_id"], "customer_id": r["customer_id"]}
            for r in self.rows
            if r["conversation_id"] == params["conversation_id"]
            and r["instance_id"] == params["instance_id"]
        ]


class FakeIdMapper:
    """DB-free IdMapper returning the deterministic UUIDs the real one derives."""

    async def resolve_client(self, client_id):
        return parse_or_deterministic_uuid(client_id)

    async def resolve_instance(self, instance_id):
        return parse_or_deterministic_uuid(instance_id)

    async def resolve_customer(self, client_id, customer_id, client_uuid=None):
        return parse_or_deterministic_uuid(f"{client_id}:{customer_id}")

    async def resolve_user(self, client_id, user_id, customer_id, customer_uuid=None, **_):
        return parse_or_deterministic_uuid(f"{client_id}:{customer_id}:{user_id}")


def _maca(b2c):
    return {"user_context_isolation": "equals_customer" if b2c else "strict"}


async def _scope(user_id, customer_id, *, b2c=False):
    with patch(
        "synap.cloud.shared.scope.attach_scope_chain",
        new=AsyncMock(return_value=None),
    ):
        return await build_scope_with_maca_mapped(
            mapper=FakeIdMapper(),
            client_id=CLIENT,
            instance_id=INSTANCE,
            user_id=user_id,
            customer_id=customer_id,
            maca_scoping=_maca(b2c),
        )


def _owner_row(user_id=OWNER, customer_id=OWNER_CUSTOMER, instance_id=INSTANCE):
    return {
        "conversation_id": coerce_conversation_id(CONVERSATION),
        "instance_id": instance_id,
        "user_id": user_id,
        "customer_id": customer_id,
    }


def _stored_compaction():
    """The fields of a CompactedContext the short-term read actually touches."""
    return SimpleNamespace(
        metadata=SimpleNamespace(
            conversation_id=coerce_conversation_id(CONVERSATION),
            compaction_id="cmp-1",
            compression_ratio=0.3,
            original_token_count=100,
            compacted_token_count=30,
            created_at=datetime.now(timezone.utc),
            source_message_range=None,
        ),
        structured_extractions=SimpleNamespace(),
        narrative_summary=SimpleNamespace(overview=SECRET_SUMMARY, current_state={}),
        verbatim_recent_messages=[],
    )


def _reader(postgres):
    storage = MagicMock()
    storage.get_latest = AsyncMock(return_value=_stored_compaction())
    storage.get_from_cache = AsyncMock(return_value=None)
    storage.load_raw_messages_from_redis = AsyncMock(return_value=[
        ConversationMessage(
            message_id="m1", role="user", content=SECRET_TURN,
            timestamp=datetime.now(timezone.utc),
        ),
    ])
    reader = RetrievalManager.__new__(RetrievalManager)
    reader.cache = FakeRedis()
    reader.compaction_storage = storage
    reader.postgres = postgres
    reader.vector = None
    reader._search_short_term_vectors = AsyncMock(return_value=[OWN_ITEM])
    reader._write_audit_st_snapshot = AsyncMock(return_value=None)
    return reader


async def _fetch(reader, *, user_id, scope, instance_id=INSTANCE, search_queries=None):
    """Call the read the way the fetch routes do: the external user id from the
    request, and the resolved customer UUID plus the scope it came from."""
    return await reader.fetch_short_term_context(
        conversation_id=CONVERSATION,
        instance_id=instance_id,
        user_id=user_id,
        customer_id=str(scope.customer_id) if scope.customer_id else None,
        client_id=scope.client_id,
        scope=scope,
        search_queries=search_queries,
    )


def _turns(ctx):
    return [t["content"] for t in ctx.recent_turns]


class TestTheOwnerStillGetsTheirConversation:

    @pytest.mark.asyncio
    async def test_user_fetch_by_the_owner_gets_summary_and_turns(self):
        reader = _reader(FakePostgres([_owner_row()]))
        scope = await _scope(OWNER, OWNER_CUSTOMER)

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert ctx.summary == SECRET_SUMMARY
        assert _turns(ctx) == [SECRET_TURN]

    @pytest.mark.asyncio
    async def test_b2c_owner_matches_the_collapsed_customer_id(self, isolation):
        # On B2C the writer stores customer_id := user_id, and the read side's
        # resolver collapses the same way.
        isolation["value"] = "equals_customer"
        reader = _reader(FakePostgres([_owner_row(customer_id=OWNER)]))
        scope = await _scope(OWNER, None, b2c=True)

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert _turns(ctx) == [SECRET_TURN]

    @pytest.mark.parametrize("stored_customer", ["", "brand-1"])
    @pytest.mark.asyncio
    async def test_b2c_rows_written_before_the_ids_were_collapsed(
        self, isolation, stored_customer,
    ):
        # Before record_message collapsed the ids on B2C, a row kept a blank
        # customer, or the one the caller also sent. The user id is the whole
        # identity there, so the owner still reads their conversation.
        isolation["value"] = "equals_customer"
        reader = _reader(FakePostgres([_owner_row(customer_id=stored_customer)]))
        scope = await _scope(OWNER, None, b2c=True)

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert _turns(ctx) == [SECRET_TURN]

    @pytest.mark.asyncio
    async def test_the_owner_when_the_scope_was_built_without_the_id_mapper(self):
        # `_build_scope` falls back to `build_scope_with_maca` when the IdMapper
        # fails. That scope must carry the external customer as well.
        reader = _reader(FakePostgres([_owner_row()]))
        scope = build_scope_with_maca(
            client_id=CLIENT, instance_id=INSTANCE, user_id=OWNER,
            customer_id=OWNER_CUSTOMER, maca_scoping=_maca(False),
        )

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert _turns(ctx) == [SECRET_TURN]


class TestNobodyElseGetsIt:

    @pytest.mark.asyncio
    async def test_another_user_of_the_same_customer(self):
        reader = _reader(FakePostgres([_owner_row()]))
        scope = await _scope("fay", OWNER_CUSTOMER)

        _, ctx = await _fetch(reader, user_id="fay", scope=scope)

        assert ctx is None
        reader.compaction_storage.get_latest.assert_not_awaited()
        reader.compaction_storage.load_raw_messages_from_redis.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_another_user_on_b2c(self, isolation):
        isolation["value"] = "equals_customer"
        reader = _reader(FakePostgres([_owner_row(customer_id=OWNER)]))
        scope = await _scope("fay", None, b2c=True)

        _, ctx = await _fetch(reader, user_id="fay", scope=scope)

        assert ctx is None

    @pytest.mark.asyncio
    async def test_the_same_user_id_under_another_customer(self):
        # B2B: "eli" at acme and "eli" at globex are two different people.
        reader = _reader(FakePostgres([_owner_row()]))
        scope = await _scope(OWNER, "globex")

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert ctx is None

    @pytest.mark.asyncio
    async def test_a_b2b_row_with_no_customer(self):
        # Every B2B write requires a customer, so a blank one says nothing
        # about whose it is.
        reader = _reader(FakePostgres([_owner_row(customer_id="")]))
        scope = await _scope(OWNER, OWNER_CUSTOMER)

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert ctx is None

    @pytest.mark.asyncio
    async def test_a_customer_scope_fetch(self):
        # customer/fetch sends user_id=None. A customer-scope read is shared
        # material only, and a conversation always belongs to one person.
        reader = _reader(FakePostgres([_owner_row()]))
        scope = await _scope(None, OWNER_CUSTOMER)

        _, ctx = await _fetch(reader, user_id=None, scope=scope)

        assert ctx is None

    @pytest.mark.asyncio
    async def test_a_client_scope_fetch(self):
        # client/fetch sends neither id.
        reader = _reader(FakePostgres([_owner_row()]))
        scope = SimpleNamespace(
            client_id=str(parse_or_deterministic_uuid(CLIENT)),
            customer_id=None,
            external_customer_id=None,
            external_user_id=None,
        )

        _, ctx = await _fetch(reader, user_id=None, scope=scope)

        assert ctx is None

    @pytest.mark.asyncio
    async def test_the_owner_ids_from_another_instance(self):
        reader = _reader(FakePostgres([_owner_row(instance_id="inst-2")]))
        scope = await _scope(OWNER, OWNER_CUSTOMER)

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert ctx is None

    @pytest.mark.asyncio
    async def test_a_conversation_with_no_row(self):
        reader = _reader(FakePostgres([]))
        scope = await _scope(OWNER, OWNER_CUSTOMER)

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert ctx is None

    @pytest.mark.asyncio
    async def test_a_row_with_no_owner(self):
        # A blank user_id names nobody, so it cannot be anybody's to read.
        reader = _reader(FakePostgres([_owner_row(user_id="")]))
        scope = await _scope(OWNER, OWNER_CUSTOMER)

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert ctx is None

    @pytest.mark.asyncio
    async def test_an_entry_already_in_the_l2_cache(self):
        # A copy cached under the intruder's own key, as the read before this
        # fix would have left it, is not served either.
        reader = _reader(FakePostgres([_owner_row()]))
        scope = await _scope("fay", OWNER_CUSTOMER)
        l2_key = CacheKeyGenerator.l2_user_context_key(
            client_id=scope.client_id,
            customer_id=str(scope.customer_id),
            user_id="fay",
            conversation_id=CONVERSATION,
        )
        reader.cache.store[l2_key] = json.dumps({
            "conversation_context": {
                "conversation_id": CONVERSATION,
                "summary": SECRET_SUMMARY,
                "recent_turns": [{"role": "user", "content": SECRET_TURN,
                                  "timestamp": "2026-11-05T00:00:00+00:00"}],
            },
        })

        _, ctx = await _fetch(reader, user_id="fay", scope=scope)

        assert ctx is None

    @pytest.mark.asyncio
    async def test_the_owner_when_the_lookup_fails(self):
        # Fails closed: when ownership cannot be checked nothing is served,
        # rather than serving whoever asked.
        reader = _reader(FakePostgres([_owner_row()], fail=True))
        scope = await _scope(OWNER, OWNER_CUSTOMER)

        _, ctx = await _fetch(reader, user_id=OWNER, scope=scope)

        assert ctx is None


class TestTheShortTermSearchIsNotTheConversation:
    """The short-term vector search is filtered by customer and user, not by
    conversation. Withholding the conversation block must not take a user's
    own items away, and must not hand a customer every user's turns."""

    @pytest.mark.asyncio
    async def test_a_user_keeps_their_own_items_before_the_conversation_exists(self):
        # The first fetch of a new conversation comes before its first message
        # is recorded, so there is no row yet.
        reader = _reader(FakePostgres([]))
        reader.vector = object()
        scope = await _scope(OWNER, OWNER_CUSTOMER)

        items, ctx = await _fetch(
            reader, user_id=OWNER, scope=scope, search_queries=["locker"],
        )

        assert ctx is None
        assert items == [OWN_ITEM]
        searched = reader._search_short_term_vectors.await_args.kwargs["scope"]
        assert searched.user_id == OWNER

    @pytest.mark.asyncio
    async def test_a_customer_fetch_does_not_search_every_users_turns(self):
        reader = _reader(FakePostgres([_owner_row()]))
        reader.vector = object()
        scope = await _scope(None, OWNER_CUSTOMER)

        items, ctx = await _fetch(
            reader, user_id=None, scope=scope, search_queries=["locker"],
        )

        assert (items, ctx) == ([], None)
        reader._search_short_term_vectors.assert_not_awaited()


@pytest.mark.parametrize(
    "owner, user_id, customer_id, is_b2c, expected",
    [
        ({"user_id": "eli", "customer_id": "acme"}, "eli", "acme", False, True),
        ({"user_id": "eli", "customer_id": "acme"}, "eli", "globex", False, False),
        ({"user_id": "eli", "customer_id": "acme"}, "eli", None, False, False),
        ({"user_id": "eli", "customer_id": ""}, "eli", "acme", False, False),
        ({"user_id": "eli", "customer_id": "brand-1"}, "eli", "eli", True, True),
        ({"user_id": "eli", "customer_id": "eli"}, "fay", "fay", True, False),
        ({"user_id": "", "customer_id": "acme"}, "eli", "acme", False, False),
        ({"user_id": "eli", "customer_id": "acme"}, None, "acme", False, False),
        (None, "eli", "acme", False, False),
    ],
)
def test_the_ownership_rule(owner, user_id, customer_id, is_b2c, expected):
    from synap.cloud.application.client_api.retrieval_manager import (
        conversation_belongs_to_caller,
    )

    assert conversation_belongs_to_caller(
        owner, user_id=user_id, customer_id=customer_id, is_b2c=is_b2c,
    ) is expected


class TestTheL1Key:
    """A whole-bundle hit returns before the owner check. Bundles cached before
    the check existed must not be reachable from a key built after it."""

    def _key(self, **kw):
        from synap.cloud.agents.models.decisions import ContextDecision, TriggerType

        decision = ContextDecision(
            decision_id="d-1", trigger_type=TriggerType.EXPLICIT_REQUEST,
            client_id=CLIENT, instance_id=INSTANCE, user_id="fay", **kw,
        )
        return RetrievalManager.__new__(RetrievalManager)._build_cache_key(decision, None)

    def test_a_key_that_names_a_conversation_misses_entries_cached_before_the_check(self, monkeypatch):
        after = self._key(conversation_id=CONVERSATION)
        monkeypatch.setattr(rm, "_OWNER_CHECKED_KEY_MARK", "")  # the key as it was built before

        assert self._key(conversation_id=CONVERSATION) != after

    def test_a_key_with_no_conversation_is_unchanged(self, monkeypatch):
        after = self._key()
        monkeypatch.setattr(rm, "_OWNER_CHECKED_KEY_MARK", "")

        assert self._key() == after


class _ConversationRowSession:
    """The `conversation` lookup `_resolve_scope_from_conversation` runs."""

    def __init__(self, rows):
        self.rows = rows

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, stmt, params):
        hit = [r for r in self.rows
               if r["conversation_id"] == params["conversation_id"]
               and r["instance_id"] == params["instance_id"]]
        row = (hit[0]["user_id"], hit[0]["customer_id"], None) if hit else None
        return SimpleNamespace(first=lambda: row)


class _RetrievalManagerStandIn:
    """Runs the real short-term read the way `fetch_context` does and returns
    its bundle. The long-term arms are not what these tests are about."""

    def __init__(self, reader):
        self.reader = reader

    async def fetch_context(self, decision, scope=None):
        from synap.cloud.agents.models.bundles import ContextBundle

        _, ctx = await self.reader.fetch_short_term_context(
            decision.conversation_id, decision.instance_id, decision.user_id,
            customer_id=str(scope.customer_id) if scope.customer_id else None,
            client_id=scope.client_id, scope=scope,
        )
        return ContextBundle(bundle_id="b-1", decision_id=decision.decision_id,
                             conversation_context=ctx)


@pytest.fixture
def routes(monkeypatch):
    """The fetch routes, wired to one stored conversation (Eli's, at acme)."""
    from synap.cloud.application.sdk_api import sdk_context
    from synap.cloud.database import connection
    from synap.cloud.shared import id_mapper
    from synap.cloud.shared import scope as scope_mod

    rows = [_owner_row()]

    async def strict(instance_id, maca_scoping=None):
        return "strict"

    monkeypatch.setattr(connection, "get_session_factory",
                        lambda: (lambda: _ConversationRowSession(rows)))
    monkeypatch.setattr(id_mapper, "get_id_mapper", lambda: FakeIdMapper())
    monkeypatch.setattr(scope_mod, "attach_scope_chain", AsyncMock(return_value=None))
    monkeypatch.setattr(scope_mod, "effective_user_context_isolation", strict)
    monkeypatch.setattr(rm, "_load_maca_config", AsyncMock(return_value=None))
    monkeypatch.setattr(sdk_context, "_b2c_check", AsyncMock(return_value=None))
    return sdk_context, _RetrievalManagerStandIn(_reader(FakePostgres(rows)))


def _auth():
    import uuid
    from synap.cloud.application.sdk_api.sdk_auth import SDKAuthContext

    return SDKAuthContext(client_id=CLIENT, instance_id=INSTANCE,
                          credential_id=uuid.uuid4(), correlation_id="")


def _served(response):
    ctx = response.conversation_context
    return ctx is not None and (SECRET_SUMMARY in (ctx.summary or "")
                                or any(SECRET_TURN in str(t) for t in ctx.recent_turns))


class TestTheRoutes:

    @pytest.mark.asyncio
    async def test_user_fetch_by_another_user(self, routes):
        sdk_context, manager = routes
        request = sdk_context.ContextFetchRequest(
            conversation_id=CONVERSATION, user_id="fay", customer_id=OWNER_CUSTOMER)

        response = await sdk_context.fetch_user_context(request, _auth(), manager)

        assert not _served(response)

    @pytest.mark.asyncio
    async def test_conversation_fetch_naming_another_user(self, routes):
        sdk_context, manager = routes
        request = sdk_context.ContextFetchRequest(
            conversation_id=CONVERSATION, user_id="fay", customer_id=OWNER_CUSTOMER)

        response = await sdk_context.fetch_conversation_context(request, _auth(), manager)

        assert not _served(response)

    @pytest.mark.asyncio
    async def test_conversation_fetch_by_the_owner(self, routes):
        sdk_context, manager = routes
        request = sdk_context.ContextFetchRequest(
            conversation_id=CONVERSATION, user_id=OWNER, customer_id=OWNER_CUSTOMER)

        response = await sdk_context.fetch_conversation_context(request, _auth(), manager)

        assert _served(response)

    @pytest.mark.asyncio
    async def test_client_fetch(self, routes):
        sdk_context, manager = routes
        request = sdk_context.ContextFetchRequest(conversation_id=CONVERSATION)

        response = await sdk_context.fetch_client_context(request, _auth(), manager)

        assert not _served(response)

    @pytest.mark.xfail(strict=True, reason=(
        "An id-less /conversation/fetch fills user_id, customer_id and the scope "
        "path from the stored conversation, so it passes the owner check as the "
        "owner. The SDK sends no ids on this call, so the route cannot refuse it "
        "yet. That case is tracked as its own issue; drop this marker when it is "
        "fixed."))
    @pytest.mark.asyncio
    async def test_conversation_fetch_with_only_a_conversation_id(self, routes):
        from fastapi import HTTPException

        sdk_context, manager = routes
        request = sdk_context.ContextFetchRequest(conversation_id=CONVERSATION)

        try:
            response = await sdk_context.fetch_conversation_context(request, _auth(), manager)
        except HTTPException as refused:
            assert refused.status_code == 400
            return
        assert not _served(response)
