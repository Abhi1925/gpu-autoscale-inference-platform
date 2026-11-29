"""Runtime settings, overridable with IP_* environment variables."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IP_")

    allowed_models: list[str] = ["sim-small", "sim-large"]
    # Admission control: new work is shed (503) once this many requests are QUEUED.
    max_queue_depth: int = 1000
    retry_after_seconds: int = 5
    sse_keepalive_seconds: float = 15.0
    # Dev entrypoint only: how many in-process simulated workers `main.py` starts.
    dev_workers: int = 2

    store_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://localhost:6379/0"
    redis_prefix: str = "ip"
    # How long finished requests, their events and idempotency keys are kept.
    retention_seconds: int = 3600


class WorkerSettings(BaseSettings):
    """Knobs for a standalone worker process (`python -m inference_platform.worker_main`)."""

    model_config = SettingsConfigDict(env_prefix="IP_WORKER_")

    concurrency: int = 4
    decode_ms: float = 20.0
    contention: float = 0.15
    cold_start_seconds: float = 0.0
    time_scale: float = 1.0
    shutdown_grace: float = 30.0
