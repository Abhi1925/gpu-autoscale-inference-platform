import pytest

from inference_platform.models import CompletionRequest
from inference_platform.store import InMemoryRequestStore


@pytest.fixture
def store() -> InMemoryRequestStore:
    return InMemoryRequestStore()


@pytest.fixture
def req() -> CompletionRequest:
    return CompletionRequest(model="sim-small", prompt="hello", max_tokens=4)
