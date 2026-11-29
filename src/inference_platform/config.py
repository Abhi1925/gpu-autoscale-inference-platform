"""Runtime settings, overridable with IP_* environment variables."""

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
