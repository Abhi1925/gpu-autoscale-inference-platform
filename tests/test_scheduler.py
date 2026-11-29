"""Control-plane behaviour: promote due retries, recover work from dead workers, and the full
crash-recovery path with real workers. Runs against both stores."""

import asyncio
import random

from inference_platform.backends import (
    GenerateRequest,
    SimulatedBackend,
    SimulatedBackendError,
    SimulatedConfig,
)
from inference_platform.models import CompletionRequest, State
from inference_platform.registry import InMemoryWorkerRegistry, WorkerInfo, WorkerStatus
from inference_platform.retry import WORKER_LOST_ERROR, RetryPolicy
from inference_platform.scheduler import Scheduler, SchedulerConfig
from inference_platform.worker import Worker, WorkerConfig


class _AlwaysMax(random.Random):
    """uniform(a, b) always returns b, so the backoff is exactly its ceiling."""

    def uniform(self, a: float, b: float) -> float:
        return b


BODY = CompletionRequest(model="sim-small", prompt="hi", max_tokens=6)
FAST = RetryPolicy(max_attempts=3, base_delay=0.01, max_delay=0.05)


def sim(**kw: object) -> SimulatedBackend:
    base: dict[str, object] = {"time_scale": 0.001, "seed": 1}
    return SimulatedBackend(SimulatedConfig(**{**base, **kw}))  # type: ignore[arg-type]


def scheduler(store, registry, policy=FAST, min_idle=0.05) -> Scheduler:
    return Scheduler(
        store, registry, policy, SchedulerConfig(interval=0.02, min_idle_seconds=min_idle)
    )


async def submit(store, req: CompletionRequest = BODY) -> str:
    record, _ = await store.create(req, None, "h", 10_000)
    return str(record.id)


async def until(cond, limit: float = 8.0) -> None:
    async with asyncio.timeout(limit):
        while not await cond():  # noqa: ASYNC110
            await asyncio.sleep(0.01)


def in_state(store, rid: str, state: State):
    async def check() -> bool:
        r = await store.get(rid)
        return r is not None and r.state is state

    return check


async def register_dead_looking_worker(store, registry, worker_id: str) -> None:
    """A worker that claimed work and then vanished: it holds an entry but has no live lease."""
    rid = await submit(store)
    claim = await store.claim_next(worker_id)
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    _ = claim, registry


async def test_failing_request_is_retried_until_it_succeeds(store, registry):
    """The backend fails the first 2 attempts of every request. With 3 attempts, the third works."""
    w = Worker(store, sim(fail_first_attempts=2), registry, WorkerConfig(), FAST)
    s = scheduler(store, registry)
    await w.start()
    await s.start()
    rid = await submit(store)
    await until(in_state(store, rid, State.SUCCEEDED))
    r = await store.get(rid)
    assert r.attempt == 3 and r.result is not None and r.result.tokens == 6
    assert await store.dead_letters() == []
    await s.stop()
    await w.stop()


async def test_request_that_always_fails_is_dead_lettered_not_retried_forever(store, registry):
    w = Worker(store, sim(error_after_tokens=1), registry, WorkerConfig(), FAST)
    s = scheduler(store, registry)
    await w.start()
    await s.start()
    rid = await submit(store)
    await until(in_state(store, rid, State.FAILED))
    r = await store.get(rid)
    assert r.attempt == 3  # exactly max_attempts, then it stops
    [dead] = await store.dead_letters()
    assert (dead.request_id, dead.attempt) == (rid, 3) and "injected failure" in dead.error
    await asyncio.sleep(0.2)
    assert (await store.get(rid)).attempt == 3  # and it really did stop
    await s.stop()
    await w.stop()


class PoisonAwareBackend(SimulatedBackend):
    """Fails every attempt of a request whose prompt is POISON, and serves the rest normally.
    The decision depends only on the request, so concurrent requests cannot affect each other."""

    async def generate(self, req: GenerateRequest):
        if req.prompt == "POISON":
            raise SimulatedBackendError("poison request")
            yield  # pragma: no cover  (makes this an async generator)
        async for token in super().generate(req):
            yield token


async def test_a_poison_request_does_not_block_healthy_ones(store, registry):
    """The DLQ's job: a request that always fails must not hold up the rest of the queue."""
    backend = PoisonAwareBackend(SimulatedConfig(max_concurrency=2, time_scale=0.001, seed=1))
    w = Worker(store, backend, registry, WorkerConfig(), FAST)
    s = scheduler(store, registry)
    await w.start()
    await s.start()
    poison = await submit(
        store, CompletionRequest(model="sim-small", prompt="POISON", max_tokens=4)
    )
    good = [await submit(store) for _ in range(5)]
    for rid in good:
        await until(in_state(store, rid, State.SUCCEEDED))
    await until(in_state(store, poison, State.FAILED))
    assert [d.request_id for d in await store.dead_letters()] == [poison]
    for rid in good:
        assert (await store.get(rid)).attempt == 1  # healthy work was never retried
    await s.stop()
    await w.stop()


async def test_work_from_a_crashed_worker_is_recovered_and_completes(store, registry):
    """The headline scenario. A worker takes a request and dies without a trace. The scheduler
    notices its lease is gone, retries the request, and a healthy worker finishes it."""
    rid = await submit(store)
    await store.claim_next("crashed-worker")
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    await store.append_token(rid, 1, "partial ")  # it got some tokens out before dying

    healthy = Worker(store, sim(), registry, WorkerConfig(), FAST)
    await healthy.start()
    s = scheduler(store, registry)
    await s.start()
    await until(in_state(store, rid, State.SUCCEEDED))

    r = await store.get(rid)
    assert r.attempt == 2 and r.result is not None
    assert "partial" not in r.result.text  # the dead attempt's tokens were discarded
    events = await store.events_after(rid, 0, 0)
    assert any(e.type == "reset" for e in events)  # and clients were told to discard them too
    assert await store.pending_claims(0) == []  # nothing left dangling
    await s.stop()
    await healthy.stop()


async def test_scheduler_never_touches_work_owned_by_a_live_worker(store, registry):
    """A slow but healthy worker keeps its lease, so a long generation is not stolen."""
    backend = sim(decode_ms=100, time_scale=1)
    w = Worker(
        store, backend, registry, WorkerConfig(heartbeat_interval=0.05, heartbeat_ttl=0.2), FAST
    )
    await w.start()
    s = scheduler(store, registry, min_idle=0.05)
    await s.start()
    rid = await submit(store, CompletionRequest(model="sim-small", prompt="x", max_tokens=15))
    await asyncio.sleep(0.8)  # far longer than min_idle, the entry sits pending the whole time
    r = await store.get(rid)
    assert r.state is State.RUNNING and r.attempt == 1
    await until(in_state(store, rid, State.SUCCEEDED))
    assert (await store.get(rid)).attempt == 1  # never retried
    assert backend.requests_started == 1
    await s.stop()
    await w.stop()


async def test_tick_reports_what_it_did(store, registry):
    rid = await submit(store)
    await store.claim_next("ghost")
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    await asyncio.sleep(0.06)
    s = scheduler(store, registry)
    result = await s.tick()
    assert result.recovered == 1 and result.outcomes == {"retry_scheduled": 1}
    assert (await store.get(rid)).state is State.RETRY_WAIT


async def test_alive_owner_is_skipped_but_counted(store, registry):
    rid = await submit(store)
    await store.claim_next("slow-but-alive")
    await store.transition(
        rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
    )
    await registry.heartbeat(
        WorkerInfo("slow-but-alive", "simulated", WorkerStatus.READY, 1, 1, True), ttl=30
    )
    await asyncio.sleep(0.06)
    result = await scheduler(store, registry).tick()
    assert result.skipped_alive == 1 and result.recovered == 0
    assert (await store.get(rid)).state is State.RUNNING


async def test_a_recently_claimed_entry_is_not_recovered_even_if_the_owner_looks_dead(
    store, registry
):
    """The min-idle guard: a worker that just claimed and has not heartbeated yet is not dead."""
    rid = await submit(store)
    await store.claim_next("brand-new-worker")
    result = await scheduler(store, registry, min_idle=60).tick()
    assert result.recovered == 0
    assert (await store.get(rid)).state is State.QUEUED


async def test_several_scheduler_replicas_recover_each_request_exactly_once(store, registry):
    ids = []
    for _ in range(10):
        rid = await submit(store)
        await store.claim_next("ghost")
        await store.transition(
            rid, expected_state=State.QUEUED, expected_attempt=1, new_state=State.RUNNING
        )
        ids.append(rid)
    await asyncio.sleep(0.06)
    # A long, fixed backoff: a recovered request must stay in RETRY_WAIT for the whole test.
    # With a short jittered backoff a later replica could legitimately promote it to attempt 2,
    # which would make this test about timing instead of exactly-once recovery.
    parked = RetryPolicy(max_attempts=3, base_delay=3600, max_delay=3600, rng=_AlwaysMax())
    replicas = [scheduler(store, registry, parked) for _ in range(5)]
    await asyncio.gather(*(r.tick() for r in replicas))
    for rid in ids:
        r = await store.get(rid)
        assert (r.state, r.attempt) == (State.RETRY_WAIT, 1), "recovered twice or not at all"
    assert await store.retry_depth() == 10


async def test_scheduler_survives_store_errors_and_keeps_running(store, registry):
    s = scheduler(store, registry)
    calls = 0
    original = store.promote_due

    async def flaky(*a, **k):
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise ConnectionError("store down")
        return await original(*a, **k)

    store.promote_due = flaky
    await s.start()
    await asyncio.sleep(0.3)
    assert calls > 2  # it kept trying after the failures
    await s.stop()


def test_worker_lost_error_is_a_safe_generic_message():
    assert "worker" in WORKER_LOST_ERROR and "token" not in WORKER_LOST_ERROR.lower()
    _ = InMemoryWorkerRegistry
