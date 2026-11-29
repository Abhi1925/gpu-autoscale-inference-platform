"""Runtime settings, overridable with IP_* environment variables."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from inference_platform.retry import RetryPolicy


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

    # Retry policy. Workers and the scheduler must agree, so both read it from here.
    retry_max_attempts: int = 3
    retry_base_delay: float = 1.0
    retry_max_delay: float = 60.0

    # Scheduler (control plane)
    scheduler_interval: float = 1.0
    # A dead owner's entry must also have been idle this long before it is recovered.
    recovery_min_idle_seconds: float = 5.0

    def retry_policy(self) -> RetryPolicy:
        return RetryPolicy(
            max_attempts=self.retry_max_attempts,
            base_delay=self.retry_base_delay,
            max_delay=self.retry_max_delay,
        )


class WorkerSettings(BaseSettings):
    """Knobs for a standalone worker process (`python -m inference_platform.worker_main`)."""

    model_config = SettingsConfigDict(env_prefix="IP_WORKER_")

    concurrency: int = 4
    decode_ms: float = 20.0
    contention: float = 0.15
    cold_start_seconds: float = 0.0
    time_scale: float = 1.0
    shutdown_grace: float = 30.0
