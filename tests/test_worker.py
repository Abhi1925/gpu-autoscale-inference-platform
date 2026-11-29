import asyncio
from collections.abc import AsyncIterator

import pytest

from inference_platform.backends import (
    GenerateRequest,
    SimulatedBackend,
    SimulatedConfig,
    Token,
)
from inference_platform.models import CompletionRequest, Result, State
from inference_platform.registry import InMemoryWorkerRegistry, WorkerStatus
from inference_platform.retry import RetryPolicy
from inference_platform.store import InMemoryRequestStore
from inference_platform.worker import (
    GENERIC_ERROR,
    SHUTDOWN_ERROR,
    Worker,
    WorkerConfig,
)

BODY = CompletionRequest(model="sim-small", prompt="hi", max_tokens=5)


def sim(**kw: object) -> SimulatedBackend:
    base: dict[str, object] = {"time_scale": 0.001, "seed": 1}
    return SimulatedBackend(SimulatedConfig(**{**base, **kw}))  # type: ignore[arg-type]


async def submit(store: InMemoryRequestStore, req: CompletionRequest = BODY) -> str:
    record, _ = await store.create(req, None, "h", 10_000)
    return record.id


async def until(cond, limit: float = 5.0) -> None:
    # Polling is deliberate: the conditions are store state, not events we can await.
    async with asyncio.timeout(limit):
        while not await cond():  # noqa: ASYNC110
            await asyncio.sleep(0.005)


async def state_is(store: InMemoryRequestStore, rid: str, state: State):
    async def check() -> bool:
        r = await store.get(rid)
        return r is not None and r.state is state

    return check


async def make_worker(store, backend, registry, policy=None, **cfg) -> Worker:
    w = Worker(store, backend, registry, WorkerConfig(**cfg), policy)
    await w.start()
    return w


async def test_worker_runs_a_request_to_completion(store, registry):
    w = await make_worker(store, sim(), registry)
    rid = await submit(store)
    await until(await state_is(store, rid, State.SUCCEEDED))
    r = await store.get(rid)
    assert r.result.tokens == 5 and r.first_token_at and r.started_at
    await w.stop()


async def test_concurrency_never_exceeds_max_concurrency(store, registry):
    """Backpressure: with 3 slots and 12 queued requests, at most 3 run at once."""
    backend = sim(max_concurrency=3, decode_ms=20, time_scale=0.05)
    w = await make_worker(store, backend, registry)
    ids = [await submit(store) for _ in range(12)]
    await until(lambda: _all_done(store, ids))
    assert backend.peak_active == 3
    await w.stop()


async def _states(store, ids, state) -> bool:
    for i in ids:
        r = await store.get(i)
        if r is None or r.state is not state:
            return False
    return True


async def _all_done(store, ids) -> bool:
    return await _states(store, ids, State.SUCCEEDED)


async def test_saturated_worker_leaves_excess_work_in_the_queue(store, registry):
    """The claim happens after the slot is taken, so a full worker holds nothing extra."""
    backend = sim(max_concurrency=2, decode_ms=100, time_scale=1)
    w = await make_worker(store, backend, registry)
    for _ in range(6):
        await submit(store)
    await asyncio.sleep(0.15)
    assert w.in_flight == 2
    assert await store.queue_depth() == 4  # still QUEUED, visible to autoscaler and shedding
    await w.stop(grace=0.01)


async def test_work_is_shared_across_workers(store, registry):
    backends = [sim(max_concurrency=2, decode_ms=10, time_scale=0.5) for _ in range(3)]
    workers = [await make_worker(store, b, registry) for b in backends]
    ids = [await submit(store) for _ in range(30)]
    await until(lambda: _all_done(store, ids))
    started = [b.requests_started for b in backends]
    assert sum(started) == 30
    assert all(n >= 3 for n in started), f"badly skewed: {started}"
    for w in workers:
        await w.stop()


async def test_cancel_mid_generation_stops_the_worker_and_frees_resources(store, registry):
    backend = sim(max_concurrency=1, decode_ms=20, time_scale=1)
    w = await make_worker(store, backend, registry)
    rid = await submit(store, CompletionRequest(model="sim-small", prompt="x", max_tokens=200))
    await until(lambda: _running_with_tokens(store, rid))
    await store.cancel(rid)
    await until(_idle(backend))
    final = await store.get(rid)
    assert final.state is State.CANCELLED and final.result is None
    assert backend.simulated_kv_tokens == 0
    await w.stop()


async def _running_with_tokens(store, rid) -> bool:
    r = await store.get(rid)
    return r.state is State.RUNNING and r.token_count > 0


def _idle(backend: SimulatedBackend):
    async def check() -> bool:
        return backend.active == 0

    return check


async def test_cancelled_while_queued_is_never_run(store, registry):
    backend = sim(max_concurrency=1, decode_ms=50, time_scale=1)
    w = await make_worker(store, backend, registry)
    blocker = await submit(store, CompletionRequest(model="sim-small", prompt="x", max_tokens=50))
    victim = await submit(store)
    await until(lambda: _running_with_tokens(store, blocker))
    await store.cancel(victim)
    await store.cancel(blocker)
    await asyncio.sleep(0.1)
    assert backend.requests_started == 1
    assert (await store.get(victim)).state is State.CANCELLED
    await w.stop()


async def test_non_retryable_backend_error_fails_at_once_with_its_message(store, registry):
    w = await make_worker(store, sim(error_after_tokens=2, error_retryable=False), registry)
    rid = await submit(store)
    await until(await state_is(store, rid, State.FAILED))
    r = await store.get(rid)
    assert "injected failure" in (r.error or "") and r.result is None and r.attempt == 1
    assert await store.dead_letters() == []  # an explained failure is not a mystery
    # and the worker keeps serving
    w.backend.config.error_after_tokens = None  # type: ignore[attr-defined]
    ok = await submit(store)
    await until(await state_is(store, ok, State.SUCCEEDED))
    await w.stop()


async def test_retryable_backend_error_schedules_a_retry_instead_of_failing(store, registry):
    w = await make_worker(store, sim(error_after_tokens=2), registry)
    rid = await submit(store)
    await until(await state_is(store, rid, State.RETRY_WAIT))
    r = await store.get(rid)
    assert r.attempt == 1 and r.error is None and "injected failure" in (r.last_error or "")
    assert await store.retry_depth() == 1
    await w.stop()


class CrashingBackend:
    name = "crashy"
    max_concurrency = 1

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def healthy(self) -> bool:
        return True

    async def generate(self, req: GenerateRequest) -> AsyncIterator[Token]:
        raise RuntimeError("db password is hunter2")
        yield Token("never")


async def test_unexpected_backend_exception_does_not_leak_to_clients(store, registry):
    w = await make_worker(store, CrashingBackend(), registry, policy=RetryPolicy(max_attempts=1))
    rid = await submit(store)
    await until(await state_is(store, rid, State.FAILED))
    r = await store.get(rid)
    assert r.error == GENERIC_ERROR and "hunter2" not in (r.error or "")
    [dead] = await store.dead_letters()  # out of attempts: kept for inspection
    assert dead.request_id == rid and "hunter2" not in dead.error
    await w.stop()


async def test_retry_wait_error_is_also_generic(store, registry):
    w = await make_worker(store, CrashingBackend(), registry)
    rid = await submit(store)
    await until(await state_is(store, rid, State.RETRY_WAIT))
    r = await store.get(rid)
    assert r.last_error == GENERIC_ERROR and "hunter2" not in (r.last_error or "")
    await w.stop()


async def test_superseded_attempt_stops_and_request_completes_once_as_attempt_2(store, registry):
    """Attempt 1 is declared dead (the Phase 5 reclaimer, simulated here) while still running.

    The stale attempt must stop producing tokens and release its backend resources, and the
    request must finish exactly once, as attempt 2, with no tokens mixed in from attempt 1.
    The commit fence itself is covered by the store contract tests.
    """
    backend = sim(max_concurrency=1, decode_ms=20, time_scale=1)
    w = await make_worker(store, backend, registry)
    rid = await submit(store, CompletionRequest(model="sim-small", prompt="x", max_tokens=10))
    await until(lambda: _running_with_tokens(store, rid))
    await store.transition(
        rid, expected_state=State.RUNNING, expected_attempt=1, new_state=State.RETRY_WAIT
    )
    await store.transition(
        rid, expected_state=State.RETRY_WAIT, expected_attempt=1, new_state=State.QUEUED
    )
    await until(await state_is(store, rid, State.SUCCEEDED))

    r = await store.get(rid)
    assert r.attempt == 2 and r.result is not None and r.result.tokens == 10
    assert backend.requests_started == 2 and backend.active == 0
    events = await store.events_after(rid, 0, 0)
    after_reset = events[[e.type for e in events].index("reset") + 1 :]
    indexes = [e.data["index"] for e in after_reset if e.type == "token"]
    assert indexes == list(range(10)), "attempt 2 tokens must be clean and contiguous"
    assert sum(e.type == "reset" for e in events) == 1
    await w.stop()


async def test_graceful_stop_drains_in_flight_work(store, registry):
    backend = sim(max_concurrency=2, decode_ms=20, time_scale=0.5)
    w = await make_worker(store, backend, registry)
    ids = [await submit(store) for _ in range(2)]
    await until(lambda: _both_running(store, ids))
    await w.stop(grace=5)
    assert await _states(store, ids, State.SUCCEEDED)


async def _both_running(store, ids) -> bool:
    return await _states(store, ids, State.RUNNING)


async def test_stop_does_not_pull_new_work(store, registry):
    backend = sim(max_concurrency=1, decode_ms=20, time_scale=0.5)
    w = await make_worker(store, backend, registry)
    first = await submit(store)
    await until(await state_is(store, first, State.RUNNING))
    stopping = asyncio.create_task(w.stop(grace=5))
    await asyncio.sleep(0.01)
    late = await submit(store)
    await stopping
    assert (await store.get(first)).state is State.SUCCEEDED
    assert (await store.get(late)).state is State.QUEUED  # left for another worker


async def test_stop_after_grace_hands_unfinished_work_back_for_immediate_retry(store, registry):
    """The request did nothing wrong, so it is retried with no backoff and without being
    dead-lettered, however many workers shut down under it."""
    backend = sim(max_concurrency=1, decode_ms=100, time_scale=1)
    w = await make_worker(store, backend, registry, policy=RetryPolicy(max_attempts=1))
    rid = await submit(store, CompletionRequest(model="sim-small", prompt="x", max_tokens=500))
    await until(lambda: _running_with_tokens(store, rid))
    await w.stop(grace=0.05)
    r = await store.get(rid)
    assert r.state is State.RETRY_WAIT and r.last_error == SHUTDOWN_ERROR
    assert await store.dead_letters() == []  # even with max_attempts=1
    assert backend.active == 0
    assert await store.promote_due() == 1  # due immediately: no backoff
    assert (await store.get(rid)).state is State.QUEUED


async def test_stop_is_idempotent(store, registry):
    w = await make_worker(store, sim(), registry)
    await w.stop()
    await w.stop()


async def test_registry_tracks_lifecycle(store, registry):
    backend = sim(cold_start_seconds=0.2, time_scale=1)
    w = Worker(store, backend, registry, WorkerConfig(worker_id="w1"))
    starting = asyncio.create_task(w.start())
    await asyncio.sleep(0.05)
    [info] = await registry.alive()
    assert info.status is WorkerStatus.STARTING  # visible during the cold start
    await starting
    [info] = await registry.alive()
    assert (info.status, info.capacity, info.backend) == (WorkerStatus.READY, 4, "simulated")
    await w.stop()
    assert await registry.alive() == []


async def test_worker_that_stops_heartbeating_expires_from_the_registry(store):
    now = [0.0]
    registry = InMemoryWorkerRegistry(clock=lambda: now[0])
    w = await make_worker(store, sim(), registry, heartbeat_interval=1, heartbeat_ttl=3)
    assert len(await registry.alive()) == 1
    now[0] = 2.9
    assert len(await registry.alive()) == 1
    now[0] = 3.1  # a crashed worker never renews, so its lease just lapses
    assert await registry.alive() == []
    await w.stop()


async def test_unhealthy_worker_stops_pulling(store, registry):
    backend = sim()
    backend.config.unhealthy = True
    w = await make_worker(store, backend, registry, unhealthy_poll=0.01)
    rid = await submit(store)
    await asyncio.sleep(0.1)
    assert (await store.get(rid)).state is State.QUEUED
    backend.config.unhealthy = False
    await until(await state_is(store, rid, State.SUCCEEDED))
    await w.stop()


def test_heartbeat_ttl_must_exceed_interval():
    with pytest.raises(ValueError):
        WorkerConfig(heartbeat_interval=2, heartbeat_ttl=2)


_ = Result  # keep import used for type clarity in future tests
