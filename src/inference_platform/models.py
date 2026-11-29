"""Domain models: request payloads, the request state machine, and API views."""

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class State(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    RETRY_WAIT = "RETRY_WAIT"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_STATES = frozenset({State.SUCCEEDED, State.FAILED, State.CANCELLED})

# docs/design/state-machine.md, as data. The store rejects anything not listed here.
ALLOWED_TRANSITIONS: dict[State, frozenset[State]] = {
    State.QUEUED: frozenset({State.RUNNING, State.CANCELLED}),
    State.RUNNING: frozenset({State.SUCCEEDED, State.RETRY_WAIT, State.FAILED, State.CANCELLED}),
    State.RETRY_WAIT: frozenset({State.QUEUED, State.CANCELLED}),
    State.SUCCEEDED: frozenset(),
    State.FAILED: frozenset(),
    State.CANCELLED: frozenset(),
}


class Priority(StrEnum):
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=64)
    prompt: str = Field(min_length=1, max_length=8000)
    max_tokens: int = Field(default=128, ge=1, le=4096)
    priority: Priority = Priority.NORMAL


class Result(BaseModel):
    text: str
    tokens: int
    finish_reason: str


def utcnow() -> datetime:
    return datetime.now(UTC)


class RequestRecord(BaseModel):
    """What the store holds for one request. Includes the prompt, so it is never returned as-is."""

    id: str
    state: State
    attempt: int = 1
    request: CompletionRequest
    created_at: datetime
    started_at: datetime | None = None
    first_token_at: datetime | None = None
    finished_at: datetime | None = None
    token_count: int = 0
    result: Result | None = None
    error: str | None = None
    # Why the previous attempt failed. Set while a retry is pending, kept for debugging.
    last_error: str | None = None


class Timings(BaseModel):
    queued_ms: float | None = None
    ttft_ms: float | None = None
    total_ms: float | None = None


def _ms(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return round((end - start).total_seconds() * 1000, 1)


class RequestView(BaseModel):
    """The public representation returned by GET and DELETE, and in the SSE `done` event."""

    id: str
    state: State
    attempt: int
    model: str
    created_at: datetime
    result: Result | None = None
    error: str | None = None
    last_error: str | None = None
    timings: Timings

    @classmethod
    def from_record(cls, r: RequestRecord) -> "RequestView":
        return cls(
            id=r.id,
            state=r.state,
            attempt=r.attempt,
            model=r.request.model,
            created_at=r.created_at,
            result=r.result,
            error=r.error,
            last_error=r.last_error,
            timings=Timings(
                queued_ms=_ms(r.created_at, r.started_at),
                ttft_ms=_ms(r.started_at, r.first_token_at),
                total_ms=_ms(r.created_at, r.finished_at),
            ),
        )


class SubmitResponse(BaseModel):
    id: str
    state: State
    attempt: int
    created_at: datetime


@dataclass(frozen=True)
class Event:
    """One entry in a request's event log. `id` is 1-based and doubles as the SSE event id."""

    id: int
    type: str
    data: dict[str, Any]
