"""The scheduler: the control plane (ADR-0002). It is NOT in the request path.

Two loops, both safe to run on several replicas at once (no leader election):

* Promote: requests whose backoff has elapsed move from RETRY_WAIT back to QUEUED, as the next
  attempt. The store does this in one atomic step per request, so two replicas cannot both
  promote the same request.
* Recover: delivered-but-unacknowledged entries whose owner has died are taken over and handed
  to the retry policy. The store acknowledges the entry first, and a replica that finds it
  already acknowledged does nothing, so Redis arbitrates between replicas.

How death is decided: an entry is recovered only if BOTH hold,
  1. its owner has no live lease in the worker registry, and
  2. the entry has been idle for at least `min_idle_seconds`.
A healthy worker on a long generation keeps renewing its lease, so it is never disturbed. A
worker that is alive but stuck is the per-attempt timeout's job (Phase 5), not this one's.
"""

import asyncio
import logging
from dataclasses import dataclass

from inference_platform.registry import WorkerRegistry
from inference_platform.retry import WORKER_LOST_ERROR, RetryPolicy
from inference_platform.store import RecoverOutcome, RequestStore

logger = logging.getLogger(__name__)


@dataclass
class SchedulerConfig:
    interval: float = 1.0
    min_idle_seconds: float = 5.0
    batch: int = 100


@dataclass
class TickResult:
    promoted: int = 0
    recovered: int = 0
    skipped_alive: int = 0
    outcomes: dict[str, int] | None = None


class Scheduler:
    def __init__(
        self,
        store: RequestStore,
        registry: WorkerRegistry,
        policy: RetryPolicy | None = None,
        config: SchedulerConfig | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.policy = policy or RetryPolicy()
        self.config = config or SchedulerConfig()
        self._task: asyncio.Task[None] | None = None

    async def tick(self) -> TickResult:
        """One pass of both loops. Exposed so tests and tools can drive it deterministically."""
        result = TickResult(outcomes={})
        result.promoted = await self.store.promote_due(self.config.batch)

        orphans = await self.store.pending_claims(self.config.min_idle_seconds, self.config.batch)
        if orphans:
            alive = {w.worker_id for w in await self.registry.alive()}
            for orphan in orphans:
                if orphan.owner in alive:
                    result.skipped_alive += 1
                    continue
                # attempt = the attempt that was running, so the policy sees the right count.
                decision = self.policy.decide(orphan.claim.attempt)
                outcome = await self.store.recover(orphan, WORKER_LOST_ERROR, decision)
                if outcome is not RecoverOutcome.ALREADY_HANDLED:
                    result.recovered += 1
                assert result.outcomes is not None
                result.outcomes[outcome.value] = result.outcomes.get(outcome.value, 0) + 1
                logger.info(
                    "recovered request %s from dead worker %s: %s",
                    orphan.claim.request_id,
                    orphan.owner,
                    outcome.value,
                )
        return result

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _run(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                # A store outage must not kill the control plane. Try again next interval.
                logger.warning("scheduler tick failed", exc_info=True)
            await asyncio.sleep(self.config.interval)
