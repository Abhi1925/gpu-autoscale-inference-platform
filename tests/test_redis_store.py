"""Behaviour that only exists in the Redis implementation: the queue, priorities, delivery
semantics and failure handling. Skipped when no Redis is reachable."""

import asyncio
from collections import Counter

import pytest
import redis.asyncio as aioredis

from inference_platform.models import CompletionRequest, Priority, State
from inference_platform.redis_store import GROUP, RedisRequestStore
from inference_platform.store import QueueFull, StoreUnavailable
from tests.conftest import REDIS_URL


@pytest.fixture
async def rs(store):
    if not isinstance(store, RedisRequestStore):
        pytest.skip("redis-only")
    return store


def body(priority: Priority = Priority.NORMAL) -> CompletionRequest:
    return CompletionRequest(model="sim-small", prompt="p", max_tokens=3, priority=priority)


async def add(rs: RedisRequestStore, priority: Priority = Priority.NORMAL) -> str:
    record, _ = await rs.create(body(priority), None, "h", 10_000)
    return record.id


async def pending(rs: RedisRequestStore, lane: str = "normal") -> int:
    info = await rs.client.xpending(f"test:stream:{lane}", GROUP)
    return int(info["pending"])


async def test_claim_hands_out_each_request_once(rs):
    ids = {await add(rs) for _ in range(10)}
    claimed = [(await rs.claim_next(f"w{i % 3}")).request_id for i in range(10)]
    assert set(claimed) == ids and len(set(claimed)) == 10


async def test_claimed_entry_is_pending_until_acked(rs):
    """At-least-once: the entry stays owned by the worker, and only ack removes it."""
    await add(rs)
    claim = await rs.claim_next("w1")
    assert await pending(rs) == 1
    await rs.ack(claim)
    assert await pending(rs) == 0
    assert (
        await rs.client.xlen("test:stream:normal") == 0
    )  # trimmed: the stream cannot grow forever
    await rs.ack(claim)  # safe twice


async def test_unacked_entry_is_redelivered_after_a_worker_dies(rs):
    """The crash scenario in miniature. Worker A claims and 'dies' without acking. B can take
    the entry over once it has been idle, which is what the Phase 4b reclaimer will automate."""
    rid = await add(rs)
    await rs.claim_next("dead-worker")
    await asyncio.sleep(0.05)
    stream = "test:stream:normal"
    _, claimed, _ = await rs.client.xautoclaim(
        stream, GROUP, "rescuer", min_idle_time=10, start_id="0"
    )
    assert [fields["id"] for _, fields in claimed] == [rid]
    # The delivery count is what bounds retries and feeds the DLQ decision.
    [entry] = await rs.client.xpending_range(stream, GROUP, "-", "+", 10)
    assert entry["consumer"] == "rescuer" and entry["times_delivered"] == 2


async def test_queue_depth_counts_only_queued(rs):
    ids = [await add(rs) for _ in range(3)]
    assert await rs.queue_depth() == 3
    await rs.cancel(ids[2])
    assert await rs.queue_depth() == 2
    claim = await rs.claim_next("w")
    assert claim.request_id == ids[0]
    await rs.transition(
        claim.request_id, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    assert await rs.queue_depth() == 1


async def test_cancelled_request_leaves_a_stale_entry_that_workers_drop(rs):
    """Cancel does not remove the stream entry (XDEL by request id would need a scan). The entry
    stays until a worker claims it, loses the fenced start, and acks it. Depth stays accurate
    because it is a counter kept by the scripts, not the stream length."""
    rid = await add(rs)
    await rs.cancel(rid)
    assert await rs.queue_depth() == 0
    assert await rs.client.xlen("test:stream:normal") == 1
    claim = await rs.claim_next("w")
    started = await rs.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    assert started is None
    await rs.ack(claim)
    assert await rs.client.xlen("test:stream:normal") == 0


async def test_admission_limit_holds_across_separate_clients(rs):
    """Two independent connections race to fill a limit of 5. Atomicity must come from Redis."""
    other = RedisRequestStore(REDIS_URL, prefix="test")
    try:

        async def attempt(store: RedisRequestStore) -> bool:
            try:
                await store.create(body(), None, "h", 5)
                return True
            except QueueFull:
                return False

        results = await asyncio.gather(*(attempt(rs if i % 2 else other) for i in range(60)))
    finally:
        await other.aclose()
    assert sum(results) == 5 and await rs.queue_depth() == 5


async def test_idempotency_key_survives_across_clients(rs):
    other = RedisRequestStore(REDIS_URL, prefix="test")
    try:
        a, created_a = await rs.create(body(), "key", "h1", 100)
        b, created_b = await other.create(body(), "key", "h1", 100)
    finally:
        await other.aclose()
    assert created_a and not created_b and a.id == b.id
    assert 0 < await rs.client.ttl("test:idem:key") <= 3600


async def test_terminal_requests_expire_but_live_ones_do_not(rs):
    short = RedisRequestStore(REDIS_URL, prefix="test", retention_seconds=100)
    try:
        live, _ = await short.create(body(), None, "h", 100)
        done, _ = await short.create(body(), None, "h", 100)
        await short.cancel(done.id)
        assert await short.client.ttl(f"test:req:{live.id}") == -1  # QUEUED: never expires
        assert 0 < await short.client.ttl(f"test:req:{done.id}") <= 100
        assert 0 < await short.client.ttl(f"test:events:{done.id}") <= 100
    finally:
        await short.aclose()


async def test_priorities_are_weighted_not_strict(rs):
    """All three lanes backlogged: high 4/7, normal 2/7, low 1/7 of pulls, so low is not starved."""
    for p in Priority:
        for _ in range(28):
            await add(rs, p)
    picked: list[Priority] = []
    for _ in range(28):
        claim = await rs.claim_next("w")
        picked.append((await rs.get(claim.request_id)).request.priority)
        await rs.ack(claim)
    assert Counter(picked) == {Priority.HIGH: 16, Priority.NORMAL: 8, Priority.LOW: 4}


async def test_empty_preferred_lane_does_not_waste_the_pull(rs):
    await add(rs, Priority.LOW)
    claim = await asyncio.wait_for(rs.claim_next("w"), 3)
    assert (await rs.get(claim.request_id)).request.priority is Priority.LOW


async def test_claim_blocks_until_work_arrives(rs):
    waiter = asyncio.create_task(rs.claim_next("w"))
    await asyncio.sleep(0.2)
    assert not waiter.done()
    rid = await add(rs)
    assert (await asyncio.wait_for(waiter, 3)).request_id == rid


async def test_events_use_sequential_ids_for_sse_resume(rs):
    rid = await add(rs)
    await rs.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    await rs.append_token(rid, 1, "a")
    events = await rs.events_after(rid, 0, 0)
    assert [e.id for e in events] == [1, 2, 3]
    assert [e.id for e in await rs.events_after(rid, 2, 0)] == [3]


async def test_events_after_blocks_then_wakes(rs):
    rid = await add(rs)
    waiter = asyncio.create_task(rs.events_after(rid, 1, 5))
    await asyncio.sleep(0.1)
    assert not waiter.done()
    await rs.cancel(rid)
    assert [e.type for e in await asyncio.wait_for(waiter, 3)] == ["state", "done"]


async def test_lost_stream_is_recreated_instead_of_wedging_workers(rs):
    """Redis restarted without persistence (or was flushed): consumer groups are gone."""
    await add(rs)
    await rs.claim_next("w")
    await rs.client.flushdb()
    rid = await add(rs)
    got = await asyncio.wait_for(rs.claim_next("w"), 5)
    assert got.request_id == rid


async def test_unreachable_redis_raises_store_unavailable():
    dead = RedisRequestStore("redis://127.0.0.1:1/0", prefix="test")
    try:
        with pytest.raises(StoreUnavailable):
            await dead.create(body(), None, "h", 10)
        with pytest.raises(StoreUnavailable):
            await dead.get("req_x")
        assert await dead.ping() is False
    finally:
        await dead.aclose()


async def test_only_one_client_wins_a_concurrent_cancel_vs_start(rs):
    """A worker starting a request and a client cancelling it race. Exactly one wins."""
    wins: Counter[str] = Counter()
    for _ in range(25):
        rid = await add(rs)
        start = rs.transition(
            rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
        )
        cancel = rs.cancel(rid)
        started, cancelled = await asyncio.gather(start, cancel)
        final = (await rs.get(rid)).state
        if started is not None:
            wins["worker"] += 1
            assert final in (State.RUNNING, State.CANCELLED)
        else:
            wins["client"] += 1
            assert final is State.CANCELLED
        assert cancelled.value in ("cancelled", "already_terminal")
    assert sum(wins.values()) == 25


_ = aioredis


async def test_promote_skips_and_clears_retry_entries_whose_request_is_gone(rs):
    """The request hash expired (or Redis lost a write) while its retry entry survived. Promoting
    it must neither crash the whole batch nor resurrect a ghost, and the dangling entry must be
    removed so it is not retried forever."""
    from inference_platform.retry import RetryDecision

    ghost = await add(rs)
    healthy = await add(rs)
    for rid in (ghost, healthy):
        await rs.claim_next("w")
        await rs.transition(
            rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
        )
        await rs.fail_attempt(rid, 1, "boom", RetryDecision(delay=0.0))
    await rs.client.delete(f"test:req:{ghost}")  # the request vanished
    assert await rs.retry_depth() == 2

    assert await rs.promote_due() == 1  # only the real one
    assert (await rs.get(healthy)).state is State.QUEUED
    assert await rs.get(ghost) is None
    assert await rs.retry_depth() == 0
