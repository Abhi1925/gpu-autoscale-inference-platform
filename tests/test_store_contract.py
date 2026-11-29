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


# --- Phase 4b: retry, promotion, recovery, dead-lettering ---------------------------------------

from inference_platform.retry import RetryDecision  # noqa: E402
from inference_platform.store import Claim, FailOutcome, Orphan, RecoverOutcome  # noqa: E402

RETRY_SOON = RetryDecision(delay=0.0)
RETRY_LATER = RetryDecision(delay=3600.0)
GIVE_UP = RetryDecision(delay=None, dead_letter=True)
FAIL_ONLY = RetryDecision(delay=None, dead_letter=False)


async def running(store, req) -> tuple[str, Claim]:
    record, _ = await make(store, req)
    claim = await store.claim_next("w1")
    assert claim.request_id == record.id
    await store.transition(
        record.id, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    return record.id, claim


async def test_fail_attempt_schedules_a_retry_and_records_why(store, req):
    rid, _ = await running(store, req)
    out = await store.fail_attempt(rid, 1, "boom", RETRY_LATER)
    assert out is FailOutcome.RETRY_SCHEDULED
    r = await store.get(rid)
    assert (r.state, r.attempt, r.last_error, r.error) == (State.RETRY_WAIT, 1, "boom", None)
    assert await store.retry_depth() == 1 and await store.queue_depth() == 0


async def test_retry_not_promoted_before_it_is_due(store, req):
    rid, _ = await running(store, req)
    await store.fail_attempt(rid, 1, "boom", RETRY_LATER)
    assert await store.promote_due() == 0
    assert (await store.get(rid)).state is State.RETRY_WAIT


async def test_due_retry_is_promoted_as_the_next_attempt_and_claimable(store, req):
    rid, _ = await running(store, req)
    await store.fail_attempt(rid, 1, "boom", RETRY_SOON)
    assert await store.promote_due() == 1
    r = await store.get(rid)
    assert (r.state, r.attempt) == (State.QUEUED, 2)
    assert await store.queue_depth() == 1 and await store.retry_depth() == 0
    claim = await store.claim_next("w2")
    assert (claim.request_id, claim.attempt) == (rid, 2)


async def test_promotion_is_not_repeated_by_a_second_scheduler(store, req):
    rid, _ = await running(store, req)
    await store.fail_attempt(rid, 1, "boom", RETRY_SOON)
    first = await store.promote_due()
    second = await store.promote_due()
    assert (first, second) == (1, 0)
    assert (await store.get(rid)).attempt == 2  # not 3


async def test_exhausted_attempts_dead_letter(store, req):
    rid, _ = await running(store, req)
    out = await store.fail_attempt(rid, 1, "always broken", GIVE_UP)
    assert out is FailOutcome.DEAD_LETTERED
    r = await store.get(rid)
    assert (r.state, r.error) == (State.FAILED, "always broken")
    [dead] = await store.dead_letters()
    assert (dead.request_id, dead.attempt, dead.error) == (rid, 1, "always broken")


async def test_non_retryable_failure_is_not_dead_lettered(store, req):
    rid, _ = await running(store, req)
    assert await store.fail_attempt(rid, 1, "bad input", FAIL_ONLY) is FailOutcome.FAILED
    assert (await store.get(rid)).state is State.FAILED
    assert await store.dead_letters() == []


async def test_fail_attempt_from_a_superseded_attempt_changes_nothing(store, req):
    """The slow worker from attempt 1 reports failure after attempt 2 has started."""
    rid, _ = await running(store, req)
    await store.fail_attempt(rid, 1, "first", RETRY_SOON)
    await store.promote_due()
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=2, new_state=State.RUNNING
    )
    out = await store.fail_attempt(rid, 1, "stale report", GIVE_UP)
    assert out is FailOutcome.FENCED
    r = await store.get(rid)
    assert (r.state, r.attempt, r.error) == (State.RUNNING, 2, None)
    assert await store.dead_letters() == []


async def test_fail_attempt_after_cancel_is_fenced(store, req):
    rid, _ = await running(store, req)
    await store.cancel(rid)
    assert await store.fail_attempt(rid, 1, "late", GIVE_UP) is FailOutcome.FENCED
    assert (await store.get(rid)).state is State.CANCELLED


async def test_cancel_while_waiting_to_retry_is_final(store, req):
    rid, _ = await running(store, req)
    await store.fail_attempt(rid, 1, "boom", RETRY_SOON)
    assert await store.cancel(rid) is CancelOutcome.CANCELLED
    assert await store.promote_due() == 0  # a cancelled request is not resurrected
    assert (await store.get(rid)).state is State.CANCELLED
    assert await store.retry_depth() == 0


async def test_full_retry_cycle_reaches_success_on_attempt_3(store, req):
    record, _ = await make(store, req)
    rid = record.id
    for attempt in (1, 2):
        claim = await store.claim_next("w")
        assert claim.attempt == attempt
        await store.transition(
            rid, expected_state=State.QUEUED, expected_attempt=attempt, new_state=State.RUNNING
        )
        assert (
            await store.fail_attempt(rid, attempt, f"try {attempt}", RETRY_SOON)
            is FailOutcome.RETRY_SCHEDULED
        )
        await store.ack(claim)
        assert await store.promote_due() == 1
    claim = await store.claim_next("w")
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=3, new_state=State.RUNNING
    )
    done = await store.transition(
        rid,
        expected_state=State.RUNNING,
        expected_attempt=3,
        new_state=State.SUCCEEDED,
        result=Result(text="ok", tokens=1, finish_reason="stop"),
    )
    assert (done.state, done.attempt) == (State.SUCCEEDED, 3)
    types = [e.type for e in await store.events_after(rid, 0, 0)]
    assert types.count("reset") == 2  # clients are told to discard tokens before each retry


async def test_pending_claims_reports_unacked_entries_with_their_owner(store, req):
    rid, claim = await running(store, req)
    await asyncio.sleep(0.05)
    [orphan] = await store.pending_claims(min_idle_seconds=0.01)
    assert (orphan.claim.request_id, orphan.owner, orphan.claim.attempt) == (rid, "w1", 1)
    assert orphan.idle_seconds >= 0.01
    assert (
        await store.pending_claims(min_idle_seconds=3600) == []
    )  # recently delivered: not orphaned
    await store.ack(claim)
    assert await store.pending_claims(min_idle_seconds=0.01) == []


async def test_recover_running_request_schedules_retry(store, req):
    rid, _ = await running(store, req)
    await asyncio.sleep(0.02)
    [orphan] = await store.pending_claims(0.01)
    assert (
        await store.recover(orphan, "worker stopped responding", RETRY_SOON)
        is RecoverOutcome.RETRY_SCHEDULED
    )
    r = await store.get(rid)
    assert (r.state, r.last_error) == (State.RETRY_WAIT, "worker stopped responding")
    assert await store.pending_claims(0.01) == []  # the entry is gone, not recovered twice


async def test_recover_when_attempts_exhausted_dead_letters(store, req):
    rid, _ = await running(store, req)
    await asyncio.sleep(0.02)
    [orphan] = await store.pending_claims(0.01)
    assert (
        await store.recover(orphan, "worker stopped responding", GIVE_UP)
        is RecoverOutcome.DEAD_LETTERED
    )
    assert (await store.get(rid)).state is State.FAILED
    assert [d.request_id for d in await store.dead_letters()] == [rid]


async def test_recover_request_that_never_started_requeues_the_same_attempt(store, req):
    """The worker claimed the entry and died before the QUEUED -> RUNNING transition."""
    record, _ = await make(store, req)
    await store.claim_next("dead")
    await asyncio.sleep(0.02)
    [orphan] = await store.pending_claims(0.01)
    assert (
        await store.recover(orphan, "worker stopped responding", RETRY_SOON)
        is RecoverOutcome.REQUEUED
    )
    r = await store.get(record.id)
    assert (r.state, r.attempt) == (State.QUEUED, 1)  # attempt 1 never ran, so it is not burned
    assert (await store.claim_next("alive")).request_id == record.id
    assert await store.queue_depth() == 1


async def test_two_schedulers_cannot_both_recover_one_entry(store, req):
    rid, _ = await running(store, req)
    await asyncio.sleep(0.02)
    [orphan] = await store.pending_claims(0.01)
    outcomes = await asyncio.gather(
        *(store.recover(orphan, "worker stopped responding", RETRY_SOON) for _ in range(8))
    )
    assert sorted(o.value for o in outcomes) == ["already_handled"] * 7 + ["retry_scheduled"]
    assert (await store.get(rid)).attempt == 1 and await store.retry_depth() == 1


async def test_recovering_a_stale_entry_never_touches_a_newer_attempt(store, req):
    """Attempt 1's entry is still pending, but attempt 2 is already running elsewhere."""
    rid, _ = await running(store, req)
    await asyncio.sleep(0.02)
    [orphan] = await store.pending_claims(0.01)
    await store.fail_attempt(rid, 1, "reported late by the live worker", RETRY_SOON)
    await store.promote_due()
    await store.claim_next("w2")
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=2, new_state=State.RUNNING
    )
    out = await store.recover(orphan, "worker stopped responding", GIVE_UP)
    assert out is RecoverOutcome.DROPPED
    r = await store.get(rid)
    assert (r.state, r.attempt) == (State.RUNNING, 2) and await store.dead_letters() == []


async def test_recovering_an_entry_for_a_finished_request_just_discards_it(store, req):
    rid, claim = await running(store, req)
    await store.transition(
        rid,
        expected_state=State.RUNNING,
        expected_attempt=1,
        new_state=State.SUCCEEDED,
        result=Result(text="ok", tokens=1, finish_reason="stop"),
    )  # the worker finished but died before it could ack
    await asyncio.sleep(0.02)
    [orphan] = await store.pending_claims(0.01)
    assert await store.recover(orphan, "x", GIVE_UP) is RecoverOutcome.DROPPED
    assert (await store.get(rid)).state is State.SUCCEEDED
    assert await store.dead_letters() == []
    _ = Orphan, claim
