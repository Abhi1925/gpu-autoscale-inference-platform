"""Dev entrypoint: `uv run uvicorn inference_platform.main:app`. Uses the temporary fake worker."""

from inference_platform.api.app import create_app

app = create_app(start_fake_worker=True)
