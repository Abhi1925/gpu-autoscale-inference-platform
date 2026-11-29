"""Contract tests for `RequestStore`.

They run against the in-memory store now. The Redis store (Phase 4) must pass the same tests by
adding itself to the `store` fixture params, which is what keeps the two implementations honest.
"""

import asyncio

import pytest

from inference_platform.models import CompletionRequest, Result, State
from inference_platform.store import (
    CancelOutcome,
    IdempotencyConflict,
    InMemoryRequestStore,
    QueueFull,
)

LIMIT = 100


async def make(store: InMemoryRequestStore, req: CompletionRequest, key: str | None = None):
    return await store.create(req, key, "hash-a", LIMIT)


async def test_create_returns_queued_attempt_1(store, req):
    record, created = await make(store, req)
    assert created
    assert (record.state, record.attempt) == (State.QUEUED, 1)
    assert await store.queue_depth() == 1


async def test_same_key_and_payload_returns_original(store, req):
    first, _ = await make(store, req, "k")
    second, created = await make(store, req, "k")
    assert not created
    assert second.id == first.id
    assert await store.queue_depth() == 1  # no duplicate was enqueued


async def test_same_key_different_payload_conflicts(store, req):
    await make(store, req, "k")
    with pytest.raises(IdempotencyConflict):
        await store.create(req, "k", "hash-b", LIMIT)


async def test_concurrent_creates_with_one_key_make_one_request(store, req):
    results = await asyncio.gather(*(make(store, req, "k") for _ in range(20)))
    assert len({r.id for r, _ in results}) == 1
    assert sum(created for _, created in results) == 1


async def test_queue_limit_is_never_exceeded_under_concurrency(store, req):
    outcomes = await asyncio.gather(
        *(store.create(req, None, "h", 5) for _ in range(50)), return_exceptions=True
    )
    assert sum(isinstance(o, QueueFull) for o in outcomes) == 45
    assert await store.queue_depth() == 5


async def test_transition_rejects_stale_attempt(store, req):
    """The fencing rule from ADR-0003: a write carrying the wrong attempt must not apply."""
    record, _ = await make(store, req)
    stale = await store.transition(
        record.id, expected_state=State.QUEUED, expected_attempt=99, new_state=State.RUNNING
    )
    assert stale is None
    assert (await store.get(record.id)).state is State.QUEUED


async def test_transition_rejects_wrong_state(store, req):
    record, _ = await make(store, req)
    out = await store.transition(
        record.id, expected_state=State.RUNNING, expected_attempt=1, new_state=State.SUCCEEDED
    )
    assert out is None


async def test_illegal_transition_raises(store, req):
    record, _ = await make(store, req)
    with pytest.raises(ValueError):
        await store.transition(
            record.id, expected_state=State.QUEUED, expected_attempt=1, new_state=State.SUCCEEDED
        )


async def test_late_result_from_superseded_attempt_is_fenced_out(store, req):
    """Worker A stalls, the request is retried as attempt 2, A wakes and tries to commit."""
    record, _ = await make(store, req)
    rid = record.id
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    await store.transition(
        rid, expected_state=State.RUNNING, expected_attempt=1, new_state=State.RETRY_WAIT
    )
    await store.transition(
        rid, expected_state=State.RETRY_WAIT, expected_attempt=1, new_state=State.QUEUED
    )
    assert (await store.get(rid)).attempt == 2

    late = await store.transition(
        rid,
        expected_state=State.RUNNING,
        expected_attempt=1,
        new_state=State.SUCCEEDED,
        result=Result(text="stale", tokens=1, finish_reason="stop"),
    )
    assert late is None
    assert (await store.get(rid)).result is None


async def test_terminal_state_is_final(store, req):
    record, _ = await make(store, req)
    assert await store.cancel(record.id) is CancelOutcome.CANCELLED
    assert await store.cancel(record.id) is CancelOutcome.ALREADY_TERMINAL
    # Even a caller that knows the exact state cannot leave a terminal state.
    with pytest.raises(ValueError):
        await store.transition(
            record.id, expected_state=State.CANCELLED, expected_attempt=1, new_state=State.QUEUED
        )
    assert (await store.get(record.id)).state is State.CANCELLED


async def test_worker_commit_after_cancel_is_fenced_out(store, req):
    """The realistic race: a worker is mid-generation, the client cancels, the worker commits."""
    record, _ = await make(store, req)
    rid = record.id
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    await store.cancel(rid)
    late = await store.transition(
        rid,
        expected_state=State.RUNNING,
        expected_attempt=1,
        new_state=State.SUCCEEDED,
        result=Result(text="x", tokens=1, finish_reason="stop"),
    )
    assert late is None
    final = await store.get(rid)
    assert final.state is State.CANCELLED and final.result is None


async def test_cancel_unknown_request(store):
    assert await store.cancel("req_nope") is CancelOutcome.NOT_FOUND


async def test_append_token_only_while_running_at_that_attempt(store, req):
    record, _ = await make(store, req)
    rid = record.id
    assert not await store.append_token(rid, 1, "x")  # still QUEUED
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    assert await store.append_token(rid, 1, "x")
    assert not await store.append_token(rid, 2, "x")  # wrong attempt
    await store.cancel(rid)
    assert not await store.append_token(rid, 1, "x")  # no longer running


async def test_events_are_ordered_and_resumable(store, req):
    record, _ = await make(store, req)
    rid = record.id
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    await store.append_token(rid, 1, "a")
    events = await store.events_after(rid, 0, 0)
    assert [e.type for e in events] == ["state", "state", "token"]
    assert [e.id for e in events] == [1, 2, 3]
    assert [e.id for e in await store.events_after(rid, 2, 0)] == [3]


async def test_events_after_wakes_when_new_event_arrives(store, req):
    record, _ = await make(store, req)
    rid = record.id
    waiter = asyncio.create_task(store.events_after(rid, 1, 5))
    await asyncio.sleep(0.01)
    assert not waiter.done()
    await store.cancel(rid)
    events = await asyncio.wait_for(waiter, 1)
    assert events and events[0].id == 2


async def test_retry_emits_reset_so_clients_discard_old_tokens(store, req):
    record, _ = await make(store, req)
    rid = record.id
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    await store.append_token(rid, 1, "a")
    await store.transition(
        rid, expected_state=State.RUNNING, expected_attempt=1, new_state=State.RETRY_WAIT
    )
    await store.transition(
        rid, expected_state=State.RETRY_WAIT, expected_attempt=1, new_state=State.QUEUED
    )
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=2, new_state=State.RUNNING
    )
    types = [e.type for e in await store.events_after(rid, 0, 0)]
    assert "reset" in types
    assert (await store.get(rid)).token_count == 0


async def test_attempt_alone_fences_a_stale_worker(store, req):
    """State matches (RUNNING both times) and ONLY the attempt differs. This isolates the fence:
    a check on state alone would let attempt 1's late result overwrite attempt 2's run."""
    record, _ = await make(store, req)
    rid = record.id
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    await store.transition(
        rid, expected_state=State.RUNNING, expected_attempt=1, new_state=State.RETRY_WAIT
    )
    await store.transition(
        rid, expected_state=State.RETRY_WAIT, expected_attempt=1, new_state=State.QUEUED
    )
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=2, new_state=State.RUNNING
    )
    assert (await store.get(rid)).state is State.RUNNING

    late = await store.transition(
        rid,
        expected_state=State.RUNNING,
        expected_attempt=1,
        new_state=State.SUCCEEDED,
        result=Result(text="stale", tokens=1, finish_reason="stop"),
    )
    assert late is None
    assert not await store.append_token(rid, 1, "stale-token")
    current = await store.get(rid)
    assert (current.state, current.attempt, current.result) == (State.RUNNING, 2, None)
