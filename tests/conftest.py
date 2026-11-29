"""Shared fixtures.

The `store` fixture runs every test that uses it against BOTH implementations. That is the point
of the contract tests: the Redis store must behave exactly like the in-memory one.

Redis tests use REDIS_URL (default redis://localhost:6379/15) and skip when no server answers.
They flush that database, so never point REDIS_URL at data you care about. DB 15 is used by
default so a developer's DB 0 is untouched.
"""

import os
from collections.abc import AsyncIterator

import pytest
import redis.asyncio as aioredis

from inference_platform.models import CompletionRequest
from inference_platform.redis_store import RedisRequestStore, RedisWorkerRegistry
from inference_platform.registry import InMemoryWorkerRegistry
from inference_platform.store import InMemoryRequestStore, RequestStore

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/15")


async def _redis_available() -> bool:
    client = aioredis.Redis.from_url(REDIS_URL, socket_connect_timeout=1)
    try:
        return bool(await client.ping())
    except Exception:
        return False
    finally:
        await client.aclose()


@pytest.fixture(params=["memory", "redis"])
async def store(request: pytest.FixtureRequest) -> AsyncIterator[RequestStore]:
    if request.param == "memory":
        yield InMemoryRequestStore()
        return
    if not await _redis_available():
        if os.environ.get("REQUIRE_REDIS"):
            pytest.fail(f"REQUIRE_REDIS is set but no Redis answers at {REDIS_URL}")
        pytest.skip(
            f"no Redis at {REDIS_URL}; start one with "
            "docker compose -f deploy/docker-compose.yml up -d"
        )
    s = RedisRequestStore(REDIS_URL, prefix="test")
    await s.client.flushdb()
    try:
        yield s
    finally:
        await s.client.flushdb()
        await s.aclose()


@pytest.fixture
async def registry(store: RequestStore) -> AsyncIterator[object]:
    if isinstance(store, RedisRequestStore):
        yield RedisWorkerRegistry(store.client, store.prefix)
    else:
        yield InMemoryWorkerRegistry()


@pytest.fixture
def req() -> CompletionRequest:
    return CompletionRequest(model="sim-small", prompt="hello", max_tokens=4)
