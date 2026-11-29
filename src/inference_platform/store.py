"""The request store: the gateway's only dependency for request state.

`RequestStore` is the contract. `InMemoryRequestStore` implements it for Phase 2; a Redis
implementation (Phase 4) must pass the same contract tests.
"""

import asyncio
import contextlib
from collections import deque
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


@dataclass(frozen=True)
class Claim:
    """A request handed to a worker. `token` identifies the queue entry so it can be acked."""

    request_id: str
    token: str = ""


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

    def __init__(self) -> None:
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
                        return Claim(self._lanes[priority].popleft())
                await self._cond.wait()

    async def ack(self, claim: Claim) -> None:
        return None  # nothing to acknowledge: popping the entry was the claim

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
