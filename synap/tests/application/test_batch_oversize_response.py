"""An oversize batch is refused with 413, not a retryable 429.

A batch larger than the whole per-minute budget can never succeed, so the
429 + Retry-After the route used to answer sent an SDK that retries on 429
into an infinite loop: no window would ever admit the batch. The refusal
now answers 413 with the limit in the detail, which no SDK treats as
"try again later".
"""
from __future__ import annotations

import uuid as _uuid

import pytest
from fastapi import HTTPException

from synap.cloud.application.ingestion.rate_limiter import RateLimitResult
from synap.cloud.application.sdk_api import sdk_memories as route_module
from synap.cloud.application.sdk_api.sdk_auth import SDKAuthContext
from synap.cloud.application.sdk_api.sdk_memories import (
    BatchCreateRequest,
    batch_create_memories,
)


def _auth():
    return SDKAuthContext(
        client_id="11111111-1111-1111-1111-111111111111",
        instance_id="22222222-2222-2222-2222-222222222222",
        credential_id=_uuid.uuid4(),
    )


def _request(n_docs: int) -> BatchCreateRequest:
    return BatchCreateRequest(
        documents=[{"document": "text", "user_id": "u"} for _ in range(n_docs)]
    )


class _StubRateLimiter:
    def __init__(self, result: RateLimitResult, per_minute: int = 100):
        self._result = result
        self._per_minute = per_minute
        self.logged = False

    async def check_batch(self, client_id, count):
        return self._result


class _StubManager:
    def __init__(self, limiter: _StubRateLimiter):
        self._rate_limiter = limiter


@pytest.fixture
def _no_b2c(monkeypatch):
    """The B2C contract check hits the instance row in the database; the
    oversize refusal under test happens after it and does not depend on it."""
    from synap.cloud.shared import b2c_contract

    async def _allow(instance_id, customer_id, *, where, user_id=None):
        return None

    monkeypatch.setattr(b2c_contract, "check_customer_id", _allow)


@pytest.mark.asyncio
async def test_an_oversize_batch_is_answered_413_with_the_limit(
    monkeypatch, _no_b2c
):
    """The oversize denial maps to 413, the detail carries the limit and the
    received count, and no Retry-After header is set."""
    denial = RateLimitResult(
        allowed=False, remaining_minute=0, remaining_day=10000, oversize=True
    )
    limiter = _StubRateLimiter(denial, per_minute=100)

    with pytest.raises(HTTPException) as exc_info:
        await batch_create_memories(
            request=_request(150),
            auth=_auth(),
            ingestion_manager=_StubManager(limiter),
        )

    exc = exc_info.value
    assert exc.status_code == 413
    assert "max 100 per request" in exc.detail
    assert "received 150" in exc.detail
    assert "split the batch" in exc.detail
    assert not (exc.headers or {}).get("Retry-After")


@pytest.mark.asyncio
async def test_a_paced_batch_is_still_answered_429(monkeypatch, _no_b2c):
    """The ordinary denial (a batch that would fit a later window) keeps the
    retryable 429 shape; the 413 is reserved for the never-fits case."""
    denial = RateLimitResult(
        allowed=False, remaining_minute=0, remaining_day=10000, retry_after=30
    )
    limiter = _StubRateLimiter(denial, per_minute=100)

    with pytest.raises(HTTPException) as exc_info:
        await batch_create_memories(
            request=_request(50),
            auth=_auth(),
            ingestion_manager=_StubManager(limiter),
        )

    exc = exc_info.value
    assert exc.status_code == 429
    assert (exc.headers or {}).get("Retry-After") == "30"


@pytest.mark.asyncio
async def test_the_batch_route_logs_the_rate_limit(monkeypatch, _no_b2c):
    """The sibling routes report a rate-limited caller through
    log_rate_limited; the batch route does the same on both refusals."""
    seen = []

    def _fake_log(auth, **kwargs):
        seen.append(auth)

    monkeypatch.setattr(route_module, "log_rate_limited", _fake_log)

    for result in (
        RateLimitResult(
            allowed=False, remaining_minute=0, remaining_day=10000, oversize=True
        ),
        RateLimitResult(
            allowed=False, remaining_minute=0, remaining_day=10000, retry_after=30
        ),
    ):
        seen.clear()
        with pytest.raises(HTTPException):
            await batch_create_memories(
                request=_request(10),
                auth=_auth(),
                ingestion_manager=_StubManager(_StubRateLimiter(result)),
            )
        assert len(seen) == 1
