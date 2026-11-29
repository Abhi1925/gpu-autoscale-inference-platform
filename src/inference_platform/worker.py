"""The worker runtime: everything distributed about running a request, independent of the engine.

One pull loop plus up to `backend.max_concurrency` handler tasks. The rules it enforces are the
ones from docs/design/worker-interface.md:

* Pull only when a slot is free. The slot is taken BEFORE claiming a request, so a saturated
  worker never holds work it cannot start. That is the backpressure (ADR-0002).
* Every state write is fenced on (state, attempt). If a write is rejected, someone else (a
  cancel, a newer attempt) owns the request, and this worker drops its work (ADR-0003).
* Cancellation is cooperative: the worker notices between tokens.
* Shutdown stops pulling, drains in-flight work within a grace period, then fails the rest.
"""

import asyncio
import logging
from dataclasses import dataclass, field

from ulid import ULID

from inference_platform.backends.base import BackendError, GenerateRequest, InferenceBackend
from inference_platform.models import Result, State
from inference_platform.registry import WorkerInfo, WorkerRegistry, WorkerStatus
from inference_platform.retry import RetryPolicy
from inference_platform.store import Claim, RequestStore

logger = logging.getLogger(__name__)

# Shown to API clients, so it must not carry internal detail.
GENERIC_ERROR = "internal worker error"
SHUTDOWN_ERROR = "worker shut down before the request finished"


@dataclass
class WorkerConfig:
    worker_id: str = field(default_factory=lambda: f"worker-{ULID()}")
    heartbeat_interval: float = 1.0
    # The lease must outlive a few missed beats, or a GC pause would look like a death.
    heartbeat_ttl: float = 3.0
    shutdown_grace: float = 30.0
    unhealthy_poll: float = 0.5
    claim_error_backoff: float = 0.5

    def __post_init__(self) -> None:
        if self.heartbeat_ttl <= self.heartbeat_interval:
            raise ValueError("heartbeat_ttl must be longer than heartbeat_interval")


class Worker:
    def __init__(
        self,
        store: RequestStore,
        backend: InferenceBackend,
        registry: WorkerRegistry,
        config: WorkerConfig | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self.store = store
        self.backend = backend
        self.registry = registry
        self.config = config or WorkerConfig()
        self.retry_policy = retry_policy or RetryPolicy()
        self._slots = asyncio.Semaphore(backend.max_concurrency)
        self._tasks: set[asyncio.Task[None]] = set()
        self._status = WorkerStatus.STARTING
        self._draining = False
        self._stopped = False
        self._pull_task: asyncio.Task[None] | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None

    @property
    def worker_id(self) -> str:
        return self.config.worker_id

    @property
    def in_flight(self) -> int:
        return len(self._tasks)

    async def start(self) -> None:
        """Register, load the backend (the cold start), then begin pulling work."""
        await self._beat()  # visible as STARTING before the (possibly slow) load begins
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        await self.backend.start()
        self._status = WorkerStatus.READY
        await self._beat()
        self._pull_task = asyncio.create_task(self._pull_loop())

    async def stop(self, grace: float | None = None) -> None:
        """Graceful shutdown: stop pulling, drain, then fail whatever is still running."""
        if self._stopped:
            return
        self._stopped = True
        grace = self.config.shutdown_grace if grace is None else grace
        self._draining = True
        self._status = WorkerStatus.DRAINING
        await self._beat()

        if self._pull_task is not None:
            self._pull_task.cancel()
            await asyncio.gather(self._pull_task, return_exceptions=True)

        if self._tasks:
            _, pending = await asyncio.wait(set(self._tasks), timeout=grace)
            for task in pending:
                task.cancel()  # each handler fails its own request (see _execute)
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        await self.backend.stop()
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            await asyncio.gather(self._heartbeat_task, return_exceptions=True)
        await self.registry.deregister(self.worker_id)

    # --- pulling ---------------------------------------------------------------------------

    async def _pull_loop(self) -> None:
        while True:
            await self._slots.acquire()
            if not await self._is_healthy():
                self._slots.release()
                await asyncio.sleep(self.config.unhealthy_poll)
                continue
            try:
                claim = await self.store.claim_next(self.worker_id)
            except asyncio.CancelledError:
                self._slots.release()
                raise
            except Exception:
                self._slots.release()
                logger.warning("claim failed, backing off", exc_info=True)
                await asyncio.sleep(self.config.claim_error_backoff)
                continue
            # No await between claiming and spawning: a cancel cannot land in the gap and
            # strand a claimed request.
            task = asyncio.create_task(self._handle(claim))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _handle(self, claim: Claim) -> None:
        # Ack only when this attempt is finished with the entry. If the store failed mid-request
        # we do NOT ack, so the entry stays pending and is redelivered (at-least-once).
        ack = False
        try:
            await self._execute(claim)
            ack = True
        except asyncio.CancelledError:
            # Shutdown past the grace period: _execute already failed the request cleanly.
            ack = self._draining
            raise
        except Exception:
            logger.exception("request %s: handler failed", claim.request_id)
        finally:
            try:
                if ack:
                    await self._ack(claim)
            finally:
                self._slots.release()

    async def _ack(self, claim: Claim) -> None:
        try:
            await self.store.ack(claim)
        except Exception:
            # Unacked entries are redelivered, and the fenced transitions make that safe.
            logger.warning("request %s: ack failed", claim.request_id, exc_info=True)

    # --- executing -------------------------------------------------------------------------

    async def _execute(self, claim: Claim) -> None:
        request_id, attempt = claim.request_id, claim.attempt
        # The claim carries the attempt it was queued for. If the request has moved on, the
        # fenced transition below rejects us and we drop the entry.
        running = await self.store.transition(
            request_id,
            expected_state=State.QUEUED,
            expected_attempt=attempt,
            new_state=State.RUNNING,
        )
        if running is None:  # cancelled while queued, or superseded: not ours to run
            return

        generation = self.backend.generate(
            GenerateRequest(
                request_id=request_id,
                attempt=attempt,
                model=running.request.model,
                prompt=running.request.prompt,
                max_tokens=running.request.max_tokens,
            )
        )
        pieces: list[str] = []
        try:
            async for token in generation:
                if not await self.store.append_token(request_id, attempt, token.text):
                    return  # cancelled or superseded mid-generation: stop producing
                pieces.append(token.text)
            await self.store.transition(
                request_id,
                expected_state=State.RUNNING,
                expected_attempt=attempt,
                new_state=State.SUCCEEDED,
                result=Result(
                    text="".join(pieces),
                    tokens=len(pieces),
                    finish_reason="length" if len(pieces) >= running.request.max_tokens else "stop",
                ),
            )
        except BackendError as exc:
            await self._fail(request_id, attempt, str(exc), retryable=exc.retryable)
        except asyncio.CancelledError:
            if self._draining:
                # Not the request's fault: hand it back for an immediate retry elsewhere.
                await self._fail(request_id, attempt, SHUTDOWN_ERROR, immediate=True)
            raise
        except Exception:
            logger.exception("request %s: backend crashed", request_id)
            await self._fail(request_id, attempt, GENERIC_ERROR)
        finally:
            # Releases backend resources (GPU memory, KV cache) however we got here.
            await generation.aclose()

    async def _fail(
        self,
        request_id: str,
        attempt: int,
        message: str,
        *,
        retryable: bool = True,
        immediate: bool = False,
    ) -> None:
        """Report a failed attempt. The policy decides: retry with backoff, fail, or dead-letter.
        The store applies the decision atomically and fenced, so a worker whose attempt was
        already superseded changes nothing."""
        decision = self.retry_policy.decide(attempt, retryable=retryable, immediate=immediate)
        await self.store.fail_attempt(request_id, attempt, message, decision)

    # --- liveness --------------------------------------------------------------------------

    async def _is_healthy(self) -> bool:
        try:
            return await self.backend.healthy()
        except Exception:
            return False

    async def _beat(self) -> None:
        try:
            info = WorkerInfo(
                worker_id=self.worker_id,
                backend=self.backend.name,
                status=self._status,
                capacity=self.backend.max_concurrency,
                in_flight=self.in_flight,
                healthy=await self._is_healthy(),
            )
            await self.registry.heartbeat(info, self.config.heartbeat_ttl)
        except Exception:
            logger.warning("heartbeat failed", exc_info=True)

    async def _heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.heartbeat_interval)
            await self._beat()
