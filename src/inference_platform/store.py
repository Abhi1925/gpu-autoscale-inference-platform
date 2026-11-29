"""The request store: the gateway's only dependency for request state.

`RequestStore` is the contract. `InMemoryRequestStore` implements it for Phase 2; a Redis
implementation (Phase 4) must pass the same contract tests.
"""

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from ulid import ULID

from inference_platform.models import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATES,
    CompletionRequest,
    Event,
    Priority,
    RequestRecord,
    Result,
    State,
    utcnow,
)
from inference_platform.priority import PriorityPicker
from inference_platform.retry import RetryDecision


@dataclass(frozen=True)
class Claim:
    """A request handed to a worker.

    `attempt` is the attempt this queue entry was created for. A worker starts the request only
    if the stored attempt still matches, and the reclaimer uses it the same way, so a stale entry
    can never act on a newer attempt. `token` identifies the entry so it can be acked.
    """

    request_id: str
    attempt: int = 1
    token: str = ""


@dataclass(frozen=True)
class Orphan:
    """A delivered-but-unacknowledged entry: its worker may have died."""

    claim: Claim
    owner: str  # the worker the entry was delivered to
    idle_seconds: float


@dataclass(frozen=True)
class DeadLetter:
    request_id: str
    attempt: int
    error: str


class FailOutcome(StrEnum):
    RETRY_SCHEDULED = "retry_scheduled"
    FAILED = "failed"  # not retried and not dead-lettered (a non-retryable error)
    DEAD_LETTERED = "dead_lettered"  # attempts ran out
    FENCED = "fenced"  # someone else owns the request now: the caller drops its work


class RecoverOutcome(StrEnum):
    RETRY_SCHEDULED = "retry_scheduled"
    FAILED = "failed"
    DEAD_LETTERED = "dead_lettered"
    REQUEUED = "requeued"  # the worker died before starting it: back on the queue, same attempt
    DROPPED = "dropped"  # stale entry (finished, cancelled, or a newer attempt): just discarded
    ALREADY_HANDLED = "already_handled"  # another scheduler replica got there first


class StoreUnavailable(Exception):
    """The backing store cannot be reached. The gateway turns this into a 503."""


class IdempotencyConflict(Exception):
    """The idempotency key was already used with a different payload."""


class QueueFull(Exception):
    """Admission control rejected the request: too many requests are already queued."""


class CancelOutcome(StrEnum):
    CANCELLED = "cancelled"
    ALREADY_TERMINAL = "already_terminal"
    NOT_FOUND = "not_found"


class RequestStore(Protocol):
    async def create(
        self,
        request: CompletionRequest,
        idempotency_key: str | None,
        payload_hash: str,
        max_queue_depth: int,
    ) -> tuple[RequestRecord, bool]:
        """Admit and enqueue a request. Returns (record, created).

        `created` is False when the idempotency key matched an earlier request with the same
        payload. Raises IdempotencyConflict for the same key with a different payload, and
        QueueFull when depth is at the limit. The depth check and the enqueue are one atomic
        step, so concurrent submits cannot overshoot the limit.
        """
        ...

    async def get(self, request_id: str) -> RequestRecord | None: ...

    async def transition(
        self,
        request_id: str,
        *,
        expected_state: State,
        expected_attempt: int,
        new_state: State,
        result: Result | None = None,
        error: str | None = None,
    ) -> RequestRecord | None:
        """Fenced state change. Returns the new record, or None if (state, attempt) did not match.

        None means someone else got there first (cancel, reclaim, a newer attempt). The caller
        must drop its work. Raises ValueError for a transition the state machine forbids.
        """
        ...

    async def append_token(self, request_id: str, attempt: int, text: str) -> bool:
        """Record one generated token. False if the request is no longer RUNNING at `attempt`."""
        ...

    async def cancel(self, request_id: str) -> CancelOutcome: ...

    async def events_after(self, request_id: str, after: int, wait_seconds: float) -> list[Event]:
        """Events with id > `after`. Waits up to `wait_seconds` if there are none yet."""
        ...

    async def fail_attempt(
        self, request_id: str, attempt: int, error: str, decision: RetryDecision
    ) -> FailOutcome:
        """Fenced on (RUNNING, attempt). Applies the retry policy's decision atomically:

        * `decision.delay` set: RUNNING -> RETRY_WAIT, due after that many seconds.
        * `decision.dead_letter`: RUNNING -> FAILED and the request is appended to the DLQ.
        * otherwise: RUNNING -> FAILED.
        """
        ...

    async def promote_due(self, limit: int = 100) -> int:
        """Move requests whose backoff has elapsed from RETRY_WAIT back to QUEUED as the next
        attempt. Returns how many. Safe to call from several scheduler replicas at once."""
        ...

    async def pending_claims(self, min_idle_seconds: float, limit: int = 100) -> list[Orphan]:
        """Delivered entries nobody has acknowledged for at least `min_idle_seconds`."""
        ...

    async def recover(self, orphan: Orphan, error: str, decision: RetryDecision) -> RecoverOutcome:
        """Take over an orphaned entry. Exactly one caller wins: the entry is acknowledged first,
        and a caller that finds it already acknowledged returns ALREADY_HANDLED."""
        ...

    async def dead_letters(self, limit: int = 100) -> list[DeadLetter]: ...

    async def retry_depth(self) -> int:
        """Requests currently waiting out a backoff."""
        ...

    async def claim_next(self, worker_id: str) -> Claim:
        """Block until a request is available and hand it to this worker. Does not change the
        request's state: the caller makes the fenced QUEUED -> RUNNING transition itself.

        Delivery is at-least-once. In Redis this is XREADGROUP, and the entry stays pending,
        owned by `worker_id`, until `ack` is called. A worker that dies leaves it pending, and
        the reclaimer (Phase 4b) hands it to someone else.
        """
        ...

    async def ack(self, claim: Claim) -> None:
        """Mark the queue entry as handled. Call only once this attempt is finished with the
        request, whatever the outcome, including 'dropped because the fence rejected me'.
        Safe to call twice."""
        ...

    async def queue_depth(self) -> int: ...

    async def ping(self) -> bool: ...

    async def aclose(self) -> None: ...


class InMemoryRequestStore:
    """Single-process store. Every mutation runs under one condition lock, which stands in for
    the atomicity Redis gives us with Lua scripts (ADR-0003)."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._retry_due: dict[str, float] = {}
        self._pending: dict[str, tuple[Claim, str, float]] = {}  # token -> (claim, owner, at)
        self._dlq: list[DeadLetter] = []
        self._token_seq = 0
        self._records: dict[str, RequestRecord] = {}
        self._events: dict[str, list[Event]] = {}
        self._idempotency: dict[str, tuple[str, str]] = {}  # key -> (payload_hash, request_id)
        self._lanes: dict[Priority, deque[str]] = {p: deque() for p in Priority}
        self._picker = PriorityPicker()
        self._cond = asyncio.Condition()

    async def create(
        self,
        request: CompletionRequest,
        idempotency_key: str | None,
        payload_hash: str,
        max_queue_depth: int,
    ) -> tuple[RequestRecord, bool]:
        async with self._cond:
            if idempotency_key is not None and idempotency_key in self._idempotency:
                known_hash, known_id = self._idempotency[idempotency_key]
                if known_hash != payload_hash:
                    raise IdempotencyConflict(idempotency_key)
                return self._records[known_id].model_copy(), False

            if self._depth() >= max_queue_depth:
                raise QueueFull

            record = RequestRecord(
                id=f"req_{ULID()}",
                state=State.QUEUED,
                request=request,
                created_at=utcnow(),
            )
            self._records[record.id] = record
            self._events[record.id] = []
            if idempotency_key is not None:
                self._idempotency[idempotency_key] = (payload_hash, record.id)
            self._emit(record, "state")
            self._lanes[request.priority].append(record.id)
            self._cond.notify_all()
            return record.model_copy(), True

    async def get(self, request_id: str) -> RequestRecord | None:
        record = self._records.get(request_id)
        return record.model_copy() if record else None

    async def transition(
        self,
        request_id: str,
        *,
        expected_state: State,
        expected_attempt: int,
        new_state: State,
        result: Result | None = None,
        error: str | None = None,
    ) -> RequestRecord | None:
        async with self._cond:
            record = self._records.get(request_id)
            if record is None or (record.state, record.attempt) != (
                expected_state,
                expected_attempt,
            ):
                return None
            self._apply(record, new_state, result, error)
            self._cond.notify_all()
            return record.model_copy()

    async def append_token(self, request_id: str, attempt: int, text: str) -> bool:
        async with self._cond:
            record = self._records.get(request_id)
            if record is None or (record.state, record.attempt) != (State.RUNNING, attempt):
                return False
            index = record.token_count
            record.token_count += 1
            if record.first_token_at is None:
                record.first_token_at = utcnow()
            self._events[request_id].append(
                Event(len(self._events[request_id]) + 1, "token", {"index": index, "text": text})
            )
            self._cond.notify_all()
            return True

    async def cancel(self, request_id: str) -> CancelOutcome:
        async with self._cond:
            record = self._records.get(request_id)
            if record is None:
                return CancelOutcome.NOT_FOUND
            if record.state in TERMINAL_STATES:
                return CancelOutcome.ALREADY_TERMINAL
            self._apply(record, State.CANCELLED, None, None)
            self._cond.notify_all()
            return CancelOutcome.CANCELLED

    async def events_after(self, request_id: str, after: int, wait_seconds: float) -> list[Event]:
        async with self._cond:
            events = self._events.get(request_id, [])
            if len(events) <= after and wait_seconds > 0:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._cond.wait(), wait_seconds)
            return list(self._events.get(request_id, [])[after:])

    async def queue_depth(self) -> int:
        return self._depth()

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None

    async def claim_next(self, worker_id: str) -> Claim:
        async with self._cond:
            while True:
                for priority in self._picker.next_order():
                    if self._lanes[priority]:
                        rid = self._lanes[priority].popleft()
                        self._token_seq += 1
                        claim = Claim(rid, self._records[rid].attempt, str(self._token_seq))
                        self._pending[claim.token] = (claim, worker_id, self._clock())
                        return claim
                await self._cond.wait()

    async def ack(self, claim: Claim) -> None:
        async with self._cond:
            self._pending.pop(claim.token, None)

    async def fail_attempt(
        self, request_id: str, attempt: int, error: str, decision: RetryDecision
    ) -> FailOutcome:
        async with self._cond:
            record = self._records.get(request_id)
            if record is None or (record.state, record.attempt) != (State.RUNNING, attempt):
                return FailOutcome.FENCED
            outcome = self._fail(record, error, decision)
            self._cond.notify_all()
            return outcome

    async def promote_due(self, limit: int = 100) -> int:
        async with self._cond:
            now = self._clock()
            due = sorted((t, rid) for rid, t in self._retry_due.items() if t <= now)[:limit]
            promoted = 0
            for _, rid in due:
                record = self._records[rid]
                if record.state is State.RETRY_WAIT:
                    self._apply(record, State.QUEUED, None, None)
                    promoted += 1
                else:
                    self._retry_due.pop(rid, None)
            if promoted:
                self._cond.notify_all()
            return promoted

    async def pending_claims(self, min_idle_seconds: float, limit: int = 100) -> list[Orphan]:
        async with self._cond:
            now = self._clock()
            found = [
                Orphan(claim, owner, now - at)
                for claim, owner, at in self._pending.values()
                if now - at >= min_idle_seconds
            ]
            return sorted(found, key=lambda o: -o.idle_seconds)[:limit]

    async def recover(self, orphan: Orphan, error: str, decision: RetryDecision) -> RecoverOutcome:
        async with self._cond:
            if self._pending.pop(orphan.claim.token, None) is None:
                return RecoverOutcome.ALREADY_HANDLED
            record = self._records.get(orphan.claim.request_id)
            if record is None or record.attempt != orphan.claim.attempt:
                return RecoverOutcome.DROPPED
            if record.state is State.QUEUED:
                self._lanes[record.request.priority].append(record.id)
                self._cond.notify_all()
                return RecoverOutcome.REQUEUED
            if record.state is State.RUNNING:
                outcome = RecoverOutcome(self._fail(record, error, decision).value)
                self._cond.notify_all()
                return outcome
            return RecoverOutcome.DROPPED

    async def dead_letters(self, limit: int = 100) -> list[DeadLetter]:
        return list(reversed(self._dlq))[:limit]

    async def retry_depth(self) -> int:
        return sum(1 for r in self._records.values() if r.state is State.RETRY_WAIT)

    def _fail(self, record: RequestRecord, error: str, decision: RetryDecision) -> FailOutcome:
        """Apply a retry decision to a RUNNING request. The caller holds the lock and has fenced."""
        if decision.delay is not None:
            record.last_error = error
            self._apply(record, State.RETRY_WAIT, None, None)
            self._retry_due[record.id] = self._clock() + decision.delay
            return FailOutcome.RETRY_SCHEDULED
        self._apply(record, State.FAILED, None, error)
        if decision.dead_letter:
            self._dlq.append(DeadLetter(record.id, record.attempt, error))
            return FailOutcome.DEAD_LETTERED
        return FailOutcome.FAILED

    def _depth(self) -> int:
        return sum(1 for r in self._records.values() if r.state is State.QUEUED)

    def _apply(
        self, record: RequestRecord, new_state: State, result: Result | None, error: str | None
    ) -> None:
        """Apply a transition. The caller holds the lock and has already checked the fence."""
        if new_state not in ALLOWED_TRANSITIONS[record.state]:
            raise ValueError(f"illegal transition {record.state} -> {new_state}")
        now = utcnow()
        previous = record.state
        record.state = new_state
        if new_state is State.RUNNING:
            record.started_at = now
            record.first_token_at = None
            record.token_count = 0
            if record.attempt > 1:
                self._emit(record, "reset", {"attempt": record.attempt})
        elif previous is State.RETRY_WAIT and new_state is State.QUEUED:
            record.attempt += 1
            self._lanes[record.request.priority].append(record.id)
        if previous is State.RETRY_WAIT:
            self._retry_due.pop(record.id, None)
        if new_state in TERMINAL_STATES:
            record.finished_at = now
            record.result = result
            record.error = error
        self._emit(record, "state")
        if new_state in TERMINAL_STATES:
            self._emit(record, "done", {"state": new_state.value})

    def _emit(
        self, record: RequestRecord, type_: str, data: dict[str, object] | None = None
    ) -> None:
        events = self._events[record.id]
        payload = (
            data if data is not None else {"state": record.state.value, "attempt": record.attempt}
        )
        events.append(Event(len(events) + 1, type_, payload))
