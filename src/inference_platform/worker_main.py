"""Standalone worker process: `python -m inference_platform.worker_main`.

Runs one Worker against Redis, so several of these form a real distributed pool. SIGTERM and
SIGINT trigger a graceful drain (stop pulling, finish in-flight work, then exit).
"""

import asyncio
import logging
import signal

from inference_platform.backends import SimulatedBackend, SimulatedConfig
from inference_platform.config import Settings, WorkerSettings
from inference_platform.factory import build_store_and_registry
from inference_platform.worker import Worker, WorkerConfig

logger = logging.getLogger("inference_platform.worker")


async def run() -> None:
    settings, ws = Settings(), WorkerSettings()
    store, registry = build_store_and_registry(settings)
    backend = SimulatedBackend(
        SimulatedConfig(
            max_concurrency=ws.concurrency,
            decode_ms=ws.decode_ms,
            contention=ws.contention,
            cold_start_seconds=ws.cold_start_seconds,
            time_scale=ws.time_scale,
        )
    )
    worker = Worker(
        store,
        backend,
        registry,
        WorkerConfig(shutdown_grace=ws.shutdown_grace),
        settings.retry_policy(),
    )

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)

    await worker.start()
    logger.info("worker %s ready (slots=%d)", worker.worker_id, ws.concurrency)
    await stop.wait()
    logger.info("worker %s draining", worker.worker_id)
    await worker.stop()
    await store.aclose()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(run())


if __name__ == "__main__":
    main()
