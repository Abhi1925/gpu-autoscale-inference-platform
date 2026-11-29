"""Worker registry: who is alive, and how loaded are they.

A worker's entry is a lease. Each heartbeat renews it, and a worker that dies simply stops
renewing, so its entry expires. Nothing has to notice the death for it to become visible, which
is the same idea as a Kafka session timeout or a Redis key with a TTL. The Redis implementation
(Phase 4) will use `SET worker:{id} ... EX ttl`.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class WorkerStatus(StrEnum):
    STARTING = "starting"  # backend is loading (cold start). Not pulling work yet.
    READY = "ready"
    DRAINING = "draining"  # shutting down. No longer pulling work.


@dataclass(frozen=True)
class WorkerInfo:
    worker_id: str
    backend: str
    status: WorkerStatus
    capacity: int
    in_flight: int
    healthy: bool


class WorkerRegistry(Protocol):
    async def heartbeat(self, info: WorkerInfo, ttl: float) -> None:
        """Register or renew a worker's lease for `ttl` seconds."""
        ...

    async def deregister(self, worker_id: str) -> None: ...

    async def alive(self) -> list[WorkerInfo]:
        """Workers whose lease has not expired."""
        ...


class InMemoryWorkerRegistry:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._entries: dict[str, tuple[WorkerInfo, float]] = {}

    async def heartbeat(self, info: WorkerInfo, ttl: float) -> None:
        self._entries[info.worker_id] = (info, self._clock() + ttl)

    async def deregister(self, worker_id: str) -> None:
        self._entries.pop(worker_id, None)

    async def alive(self) -> list[WorkerInfo]:
        now = self._clock()
        return sorted(
            (info for info, expires in self._entries.values() if expires > now),
            key=lambda i: i.worker_id,
        )
