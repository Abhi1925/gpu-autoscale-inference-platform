import asyncio

import pytest

from inference_platform.backends import (
    GenerateRequest,
    SimulatedBackend,
    SimulatedBackendError,
    SimulatedConfig,
)


def greq(max_tokens: int = 5, prompt: str = "hello world") -> GenerateRequest:
    return GenerateRequest("req_1", 1, "sim-small", prompt, max_tokens)


def fast(**kw: object) -> SimulatedConfig:
    return SimulatedConfig(time_scale=0.001, seed=1, **kw)  # type: ignore[arg-type]


async def collect(backend: SimulatedBackend, req: GenerateRequest) -> list[str]:
    return [t.text async for t in backend.generate(req)]


async def test_generates_exactly_max_tokens():
    assert len(await collect(SimulatedBackend(fast()), greq(7))) == 7


def test_decode_time_grows_with_concurrency_so_throughput_saturates():
    """The property that makes load tests and autoscaling meaningful: a worker has a knee."""
    cfg = SimulatedConfig(decode_ms=20, contention=0.15)
    ns = (1, 2, 4, 8, 16, 64)
    throughput = [n / cfg.decode_delay(n) for n in ns]
    assert throughput == sorted(throughput)  # more concurrency never lowers total throughput
    # Marginal throughput per extra concurrent request keeps shrinking: diminishing returns.
    marginal = [
        (throughput[i + 1] - throughput[i]) / (ns[i + 1] - ns[i]) for i in range(len(ns) - 1)
    ]
    assert marginal == sorted(marginal, reverse=True)
    assert throughput[-1] < 1 / (0.020 * 0.15)  # and it never passes the asymptote


def test_slow_factor_scales_latency():
    base = SimulatedConfig(decode_ms=20)
    slow = SimulatedConfig(decode_ms=20, slow_factor=3)
    assert slow.decode_delay(1) == pytest.approx(3 * base.decode_delay(1))


async def test_error_after_tokens_raises_after_that_many():
    backend = SimulatedBackend(fast(error_after_tokens=2))
    seen: list[str] = []
    with pytest.raises(SimulatedBackendError):
        async for t in backend.generate(greq(10)):
            seen.append(t.text)
    assert len(seen) == 2


async def test_resources_released_after_error_cancel_and_early_close():
    """KV-cache and slot accounting must return to zero however a request ends."""
    backend = SimulatedBackend(fast(error_after_tokens=1))
    with pytest.raises(SimulatedBackendError):
        await collect(backend, greq())
    assert (backend.active, backend.simulated_kv_tokens) == (0, 0)

    backend = SimulatedBackend(SimulatedConfig(time_scale=1, decode_ms=50, seed=1))
    task = asyncio.create_task(collect(backend, greq(100)))
    await asyncio.sleep(0.1)
    assert backend.active == 1 and backend.simulated_kv_tokens > 0
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert (backend.active, backend.simulated_kv_tokens) == (0, 0)

    backend = SimulatedBackend(fast())
    gen = backend.generate(greq(50))
    await anext(gen)
    await gen.aclose()
    assert (backend.active, backend.simulated_kv_tokens) == (0, 0)


async def test_hang_stops_producing_until_cancelled():
    backend = SimulatedBackend(fast(hang_after_tokens=2))
    seen: list[str] = []

    async def run() -> None:
        async for t in backend.generate(greq(10)):
            seen.append(t.text)

    task = asyncio.create_task(run())
    await asyncio.sleep(0.05)
    assert len(seen) == 2 and not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert backend.active == 0


async def test_failure_probability_is_reproducible_with_a_seed():
    async def failures() -> int:
        b = SimulatedBackend(fast(error_probability=0.5))
        n = 0
        for _ in range(40):
            try:
                await collect(b, greq(5))
            except SimulatedBackendError:
                n += 1
        return n

    first, second = await failures(), await failures()
    assert first == second and 0 < first < 40


async def test_cold_start_delay_is_spent_in_start():
    backend = SimulatedBackend(SimulatedConfig(cold_start_seconds=0.2, time_scale=1))
    t = asyncio.get_running_loop().time()
    await backend.start()
    assert asyncio.get_running_loop().time() - t >= 0.19


async def test_unhealthy_flag_is_live():
    backend = SimulatedBackend(fast())
    assert await backend.healthy()
    backend.config.unhealthy = True
    assert not await backend.healthy()
