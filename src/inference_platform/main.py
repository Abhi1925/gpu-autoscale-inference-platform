"""Dev entrypoint: `uvicorn inference_platform.main:app`. Runs simulated workers in-process."""

from inference_platform.api.app import create_app
from inference_platform.config import Settings

_settings = Settings()
app = create_app(settings=_settings, worker_count=_settings.dev_workers)
