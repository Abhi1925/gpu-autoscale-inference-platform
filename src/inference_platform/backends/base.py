"""The contract between the worker runtime and an inference engine.

The runtime owns everything distributed (pulling, fencing, heartbeats, shutdown). A backend only
turns a prompt into tokens. That split is what lets `SimulatedBackend` and a real vLLM adapter
be swapped without touching the runtime.
"""

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class GenerateRequest:
    request_id: str
    attempt: int
    model: str
    prompt: str
    max_tokens: int


@dataclass(frozen=True)
class Token:
    text: str


class BackendError(Exception):
    """A failure the backend wants reported. The message is shown to API clients, so it must
    never contain prompts, credentials or internal hostnames.

    `retryable=False` marks an error no retry can fix (for example, the backend rejected the
    request itself). The request then fails immediately instead of burning its attempts.
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class InferenceBackend(Protocol):
    name: str

    @property
    def max_concurrency(self) -> int:
        """How many requests this backend can run at once. The worker sizes its slots from it."""
        ...

    async def start(self) -> None:
        """Load the model or connect to the engine. This is where cold-start time is spent."""
        ...

    async def stop(self) -> None: ...

    async def healthy(self) -> bool: ...

    def generate(self, req: GenerateRequest) -> AsyncGenerator[Token, None]:
        """Yield tokens as they are produced.

        Must be an async generator, so the runtime can `aclose()` it. Closing or cancelling it
        must release every resource the request holds (GPU memory, KV cache, connections).
        """
        ...
