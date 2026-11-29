"""Standalone scheduler process: `python -m inference_platform.scheduler_main`.

Run one or several replicas. They coordinate through Redis, not through each other.
"""

import asyncio
import logging
import signal

from inference_platform.config import Settings
from inference_platform.factory import build_store_and_registry
from inference_platform.scheduler import Scheduler, SchedulerConfig

logger = logging.getLogger("inference_platform.scheduler")


async def run() -> None:
    settings = Settings()
    store, registry = build_store_and_registry(settings)
    scheduler = Scheduler(
        store,
        registry,
        settings.retry_policy(),
        SchedulerConfig(
            interval=settings.scheduler_interval,
            min_idle_seconds=settings.recovery_min_idle_seconds,
        ),
    )
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)

    await scheduler.start()
    logger.info("scheduler running (interval=%.1fs)", settings.scheduler_interval)
    await stop.wait()
    await scheduler.stop()
    await store.aclose()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(run())


if __name__ == "__main__":
    main()
