from collections.abc import AsyncIterator

import httpx
import pytest

from inference_platform.api.app import create_app
from inference_platform.backends import SimulatedConfig
from inference_platform.config import Settings


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """Gateway with one fast simulated worker running. No sockets, no real server."""
    app = create_app(
        settings=Settings(), worker_count=1, backend_config=SimulatedConfig(time_scale=0.01)
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


@pytest.fixture
async def idle_client() -> AsyncIterator[httpx.AsyncClient]:
    """Gateway with NO worker: submitted requests stay QUEUED."""
    app = create_app(settings=Settings(max_queue_depth=2))
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


BODY = {"model": "sim-small", "prompt": "hi", "max_tokens": 4}
